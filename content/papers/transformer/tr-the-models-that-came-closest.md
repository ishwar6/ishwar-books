---
title: "The Models That Came Closest"
description: "Before the Transformer, other models had already removed the loop over the words. How far can a word see in each of them, and what does one attention step cost?"
part: 1.4
covers: "§2"
date: 2026-10-18
tags: [transformer, attention, machine-translation, recurrent-networks, nlp]
---

News travels from village to village. If each village talks only to its neighbours, a message needs a hundred days to cross a hundred villages. If everyone has a telephone, it needs one call.

By early 2017, several teams had models without the slow loop over the words. They could train in parallel. So why was there still room for a new design? Section 2 of the paper answers in four short paragraphs. The question is how many steps lie between two words that are far apart. The Transformer uses **attention** for this, a weighted average over all the words.

## The models that came closest {§2}

The second section of the paper is short. It names the models that had already tried to remove the loop, and it says why they were not enough.

> [!PAPER] · §2
> [![The first paragraph of the Background section, with Extended Neural GPU, ByteNet, ConvS2S, computing hidden representations in parallel, linearly for ConvS2S and logarithmically for ByteNet, constant number of operations, reduced effective resolution and Multi-Head Attention highlighted](/img/papers/transformer/p1-background-1.png)](/img/papers/transformer/p1-background-1.png)
>
> **What it says:** the Extended Neural GPU, ByteNet and ConvS2S use convolutional networks, "computing hidden representations in parallel for all input and output positions". But the number of operations to relate two positions "grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet". In the Transformer, it is "a constant number of operations", at the cost of "reduced effective resolution", which "Multi-Head Attention" counteracts.
>
> **What it means:**
>
> Convolutional models had already solved the speed problem. A convolution looks at a small window of neighbouring words, and it can process all the windows of a sentence at the same time. So these models trained in parallel, like the Transformer.
>
> Their weakness is reach. One layer with a window of 3 words links each word only with its close neighbours. To connect two words far apart, the signal must climb through many layers, like news that travels from village to village. ConvS2S needs more layers in proportion to the distance. ByteNet spaces its windows wider in each layer, so it needs fewer layers, but the number still grows. The paper cites earlier work: the longer this path, the harder it is to learn the link.
>
> In the Transformer, any two words are one attention step apart. The cost is a blur. Attention mixes many words into one weighted average, and an average loses detail. Imagine that "it" needs "dog" for its gender and "tired" for its meaning. One average of the two is neither. The fix is several attention steps side by side, each free to look at a different word: **multi-head attention**, which [a later page](tr-multi-head-attention.md) explains.

> [!DEFINITION] Convolutional layer (for text)
> A layer that slides a small window along the sentence, for example 3 words wide. At each place, it computes a weighted sum of the vectors in the window with learned weights. All the places can be computed at the same time. A **dilated** convolution skips words. Its window covers, for example, every second or every fourth word. So it reaches further with the same number of weights.

How many layers does a signal climb? Take a causal convolution of width $$k$$, as in ConvS2S's decoder. Causal means that it looks only at this word and at earlier ones. Each layer reaches $$k - 1$$ more words back. With $$L$$ layers, the reach is $$L(k-1)$$ words.

Now take dilated layers of width 2 in the style of ByteNet, with gaps of 1, 2, 4, 8 words. In each layer, a signal can stay or jump back by the gap: to go back 10 words, it takes the jumps 8 and 2. So the reach after $$L$$ layers is $$1 + 2 + 4 + \dots + 2^{L-1} = 2^L - 1$$. To link two words $$d$$ positions apart, the number of layers is:

$$
L_{\text{conv}} = \left\lceil \frac{d}{k-1} \right\rceil, \qquad L_{\text{dilated}} = \left\lceil \log_2 (d+1) \right\rceil, \qquad L_{\text{attention}} = 1
$$

The brackets $$\lceil \cdot \rceil$$ round up to the next whole number. A worked case: $$d = 10$$ and $$k = 3$$ give $$\lceil 10 / 2 \rceil = 5$$ convolution layers and $$\lceil \log_2 11 \rceil = \lceil 3.46 \rceil = 4$$ dilated layers. A recurrent network needs 10 steps. Our script prints the table for four distances:

```text
== 5. Layers a signal crosses between two words d positions apart
   ConvS2S: kernel width 3, each layer reaches 2 more words back; ByteNet: kernel width 2, dilations 1, 2, 4, ...
    d  recurrent  ConvS2S  ByteNet  self-attention
    2          2        1        2               1
   10         10        5        4               1
   50         50       25        6               1
  200        200      100        8               1
```

At 200 words apart, a recurrent network needs 200 steps and a ConvS2S-style stack needs 100 layers. The dilated stack needs 8. Self-attention needs 1 at every distance. These are idealised counts for one layout of each model. The real ConvS2S and ByteNet use other widths, and ByteNet starts again with a gap of 1 after a few layers. [Part 4](part-4-why-self-attention.md) reads the paper's own table of these costs, Table 1.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Steps to link two words that are 200 positions apart: recurrent 200, ConvS2S 100, ByteNet 8, self-attention 1."><text class="sk-t sk-b" x="16" y="32" font-size="22" text-anchor="start">linking two words that are 200 apart</text><text class="sk-t" x="152" y="90" font-size="19.5" text-anchor="end">recurrent</text><path class="sk-fbad" d="M172 60L546 60Q554 60 554 68L554 96Q554 104 546 104L172 104Q164 104 164 96L164 68Q164 60 172 60Z"/><path class="sk-lbad sk-hatch" d="M167 63 C167 63, 167 63, 167 63 M167 63 C167 63, 167 63, 167 63 M165.7 78 C172.1 72.9, 174.9 70.1, 180.3 62.9 M166.5 76.6 C170.6 73.3, 173.9 70.2, 178.1 63.2 M167.6 92.3 C177.2 81.9, 186.3 69.2, 191.8 63.5 M166 91.3 C172.5 82.6, 180.2 74.6, 191.2 62.7 M167.8 100.5 C179.8 90.7, 191.9 78, 201 61.7 M168.8 101.7 C179.2 89.5, 189.5 79.9, 202.5 63 M182.1 99.7 C189.1 91.1, 194.3 82.7, 213.8 65 M182.7 100 C194 88.5, 206.2 74.2, 214.2 64.1 M194.5 99.4 C201.9 90.9, 211.7 81.5, 224.5 62.5 M194.2 100.8 C204.8 87.4, 216 75.3, 226.7 63.8 M206.1 100.3 C214.2 88.1, 223.9 75.4, 237.9 61.6 M205.8 101.4 C214 92, 220.6 83.4, 237.8 62.2 M217.7 101.7 C222 92.5, 232.8 84.2, 249.3 64.9 M216.5 100.4 C226 91.1, 232.9 81.5, 251 63.7 M230.5 100.5 C236.1 91.2, 244.4 82.3, 262.8 61.7 M228.9 100.5 C241.7 87.4, 252.2 73.6, 263.6 62.3 M239.4 101 C253 91.9, 259.2 78.4, 272.4 61.7 M242 100.1 C249.5 92.1, 256.2 83.6, 274.9 63.5 M251.3 100.4 C263.5 88.3, 276 74.8, 286.8 61.5 M253.9 101 C264.7 88.4, 275 76.2, 285.5 64.2 M263.9 98.7 C278.1 86.4, 291.1 72, 298.2 64.9 M264.7 100.3 C276.9 85.4, 291.5 71.9, 298 63.2 M276.2 102.4 C284.1 93, 294 85.7, 312 62.3 M275.9 102.2 C288.1 87.3, 301.4 74.4, 309.9 62.9 M288.5 103.3 C299.9 89.2, 313.1 76, 323.2 64.5 M289.7 101.4 C295.2 92.6, 304 84.9, 321.7 63.2 M300.9 99.3 C315 86.6, 326.9 70.4, 334.2 63.8 M300.9 100.9 C311 90.4, 319.3 79.8, 333.7 63.5 M312.5 100 C321.9 92.5, 330.7 80.9, 344.8 63.2 M313.9 100.1 C323.6 88.7, 334.9 76.7, 345.7 63.3 M324.1 99 C333.8 90.8, 345.9 77.8, 359.7 64.8 M324.5 99.9 C333.9 91.3, 342.5 80.1, 358 64.1 M334.7 101 C350.2 85.5, 360 74.2, 370 63.5 M336.5 100 C345.3 92.2, 352.2 83.2, 370.7 63.9 M348.1 102.5 C358.3 87.6, 370.6 74.3, 383.5 62 M348 102.3 C358 89.7, 367.3 79.5, 382.3 63.9 M358.7 102.1 C368.1 93.1, 379.6 79.7, 395.7 60.8 M359.7 101 C369.5 90.7, 378 81.1, 394 62.1 M373.1 99.2 C385.5 87.7, 395.6 73.8, 404.1 63 M373.1 102 C383.2 87.9, 395.5 76.1, 405.6 62.8 M382.6 99.4 C392.5 93.8, 398.8 83.1, 417.5 61.4 M383.4 100.7 C392.8 92.2, 400.5 83.3, 416.3 62.5 M396.4 100.5 C402.6 92.7, 412.1 80.4, 427.1 64.2 M396.5 101.8 C407.5 85.7, 420.4 74.2, 428.2 63.1 M407.2 101.2 C415.8 95.7, 420.2 87.4, 442.6 64.6 M408.4 99.9 C418.4 89.4, 429.3 76.9, 440.7 62.1 M420.3 99.9 C429 94.2, 435.7 84.3, 453.4 62.9 M419.8 101.8 C430.3 89.1, 440.1 76.3, 452.8 62.4 M430.5 100.9 C441.2 93.2, 447.8 82.5, 466.3 60.6 M431.2 101.6 C444.1 87.7, 455.8 73.6, 465.6 62.9 M443.5 99.2 C451.8 90.8, 463.5 79.8, 475.1 61.4 M443.5 100.3 C454.3 89.6, 464.9 76.5, 476.3 63.9 M456.9 99.5 C464.9 93.6, 470.9 84.2, 488.8 61.3 M455.3 100.8 C465 90, 475.2 79, 489.6 63.9 M467.8 102.2 C474.9 89.5, 485.1 80.8, 501.3 62.9 M468.9 101.5 C478.1 88.5, 489 78.1, 501.8 64 M481.1 99.5 C486.5 93, 496.2 81.8, 511.2 60.8 M479.6 102 C487.1 93, 496 83.8, 512.6 62.5 M489.4 101.4 C504.2 88.7, 519.1 72.5, 525.7 64.9 M492 101.3 C505.1 85.3, 517.5 71.3, 525.1 62.3 M504.7 100.9 C516.8 88.1, 526.4 76.3, 537.8 63.5 M504 101.1 C513.8 86.4, 527.5 72.8, 537.5 61.9 M516.1 99.9 C526 91.5, 534.7 78.1, 548.3 63.4 M515.8 101.5 C525.5 90.5, 535.1 77.6, 547.9 62.7 M529.3 100.7 C531.9 91.4, 540.8 88, 549.2 73.6 M528.7 100.6 C534.9 93.8, 540.3 86.1, 550.4 74.1 M539.3 100.6 C544.9 95.5, 546.7 89.8, 550.2 86 M540.3 100 C543.4 97.5, 545.6 92.3, 552.1 87.5"/><path class="sk-lbad" d="M172.6 61.1 C246.4 57.7, 322.6 58.2, 545.8 60.8 M171.9 59.4 C311 58.3, 449.2 59.3, 546.2 59.3 M546 60 C553.1 58.1, 554 61.3, 554.9 66.5 M545.8 60.4 C550.1 61.2, 552.8 63.4, 555.1 69.4 M554.3 66.1 C552.5 75.2, 553.8 81.9, 552 98 M554.3 68.3 C554.1 74.6, 553.4 79.4, 553 95.9 M554 96 C554.7 99.4, 549.9 106.1, 544.8 103.7 M555.1 94.5 C555.3 101.6, 551 104.1, 545.9 106 M545.2 104.2 C400.8 103.1, 254.8 104.2, 173.3 105.1 M546.4 104.6 C442.9 103.8, 338.4 103.5, 172 104 M172 104 C168.8 103.9, 166 99.2, 165.5 94.1 M170.3 102.4 C167.6 105.3, 163.9 102.2, 162.6 94.8 M162.6 94.5 C164 88.6, 164.8 78.9, 164.8 69.8 M164.2 95.5 C164 87.8, 163.3 80.5, 163.9 67.2 M164 68 C165.1 60.5, 168.2 59.1, 170.6 59.9 M165.2 68.9 C165.4 60.8, 165.8 58.4, 172 59.5 M172 60 C172 60, 172 60, 172 60 M172 60 C172 60, 172 60, 172 60"/><text class="sk-t sk-b" x="359" y="90" font-size="20" text-anchor="middle">200 steps</text><text class="sk-t" x="152" y="156" font-size="19.5" text-anchor="end">ConvS2S</text><path class="sk-f2" d="M172 126L351 126Q359 126 359 134L359 162Q359 170 351 170L172 170Q164 170 164 162L164 134Q164 126 172 126Z"/><path class="sk-l2 sk-hatch" d="M166.9 129.2 C166.9 129.2, 166.9 129.2, 166.9 129.2 M166.9 129.2 C166.9 129.2, 166.9 129.2, 166.9 129.2 M166.2 142.9 C172.8 138.5, 174.4 133.9, 178.9 130.8 M167.1 143.3 C171.6 136.8, 176.2 132.3, 179.7 129.7 M168.3 157 C171.1 152.4, 179.1 145.9, 193.1 129.8 M166 157.7 C172.4 149.6, 180 141.7, 191.4 127.8 M168.9 168.4 C178.5 158.2, 186 149.5, 201.8 127.9 M169.3 166.9 C175.8 159, 184.6 149.5, 202.4 127.7 M178.8 169.5 C193.4 153.3, 206.9 138.8, 215.3 127.9 M180.6 167.7 C190.4 159.3, 198.6 146.5, 213.4 128.9 M193.2 169.8 C201.2 160, 206 153.2, 227.6 129.7 M191.6 167.8 C203.7 155.7, 217 142.3, 226.7 129.2 M206 168.5 C216 156.9, 226.3 147.7, 236.4 131.1 M203.7 168.6 C212 158.7, 220.9 147.8, 239.4 130 M218.3 168 C222.8 158.7, 229.4 149.3, 250.7 127.9 M215.5 168.3 C224.8 158.4, 231.9 150.4, 251 129.2 M228.8 169.1 C241 153.2, 251.7 137.6, 261.5 128.8 M229.3 169.1 C240.2 156, 251.1 140.5, 262.2 129.6 M240.6 168 C255.4 153.2, 267.2 140.6, 273.1 127.9 M240.7 168.1 C251.7 155.7, 263.5 141.3, 275 128.4 M250 169.7 C265.8 155.1, 278.9 137, 286.9 127.8 M251 168 C263.5 155.7, 274.7 142.8, 285.1 129.4 M263.3 167 C276.6 155.4, 287.8 140.6, 300 127.2 M264.3 169.1 C271 160, 279.7 148.7, 298.1 130 M277.2 167.1 C287.8 153.1, 298.9 141.8, 308.1 130.1 M275.5 168.9 C287.2 157.1, 296 143.7, 309.4 128.5 M289.6 166.4 C298.5 157.7, 307.8 144, 321.4 128.6 M288.6 168.6 C295.6 159.3, 305.5 149.7, 322.7 127.9 M299.5 167.6 C313.1 152.7, 326.7 138.5, 336 131 M299.6 168.3 C307.9 160.4, 315.1 151.5, 333.5 129.2 M313.4 167.3 C325.6 153.5, 337 137.4, 346.4 129.2 M310.6 169.4 C318.4 160.1, 325.9 152.7, 346.8 129.4 M321.8 169.9 C337 158.2, 345.5 143.2, 356.4 128.3 M324.2 169.4 C334.6 154.7, 346.9 142.1, 358 130.3 M337.1 166.3 C341.1 160, 347.5 155.1, 358.8 143.4 M336.5 167.5 C342.1 159.7, 349.7 153.9, 357.2 144.6 M347.7 168.8 C348.9 164.8, 353.4 163.2, 356.5 156.9 M347 168.3 C349.6 166.6, 350.9 164.3, 356.1 157.1"/><path class="sk-l2" d="M170.4 125.6 C206.5 130.1, 244.1 129.1, 348.9 128.1 M172.6 125.6 C209.6 126.7, 248.3 127, 350.1 126.6 M351 126 C354.8 127.5, 359.6 129.8, 360.7 134.8 M349.1 125.9 C358 125.6, 359.4 126.4, 361 133.9 M359.9 133.2 C357 140.3, 359.8 151.9, 358.1 164 M359 134.6 C358.2 143.3, 360.1 152.9, 359.7 162.2 M359 162 C359.3 166.5, 358.4 172, 350 169 M359.9 160.7 C359.9 165.8, 355.3 168.2, 350.2 170.7 M350.9 172.1 C307.4 167.9, 267.2 168, 174.2 168.3 M350.3 171 C290.2 170.1, 227.4 170, 172.3 170.2 M172 170 C165.5 170.4, 165.9 166.3, 163.2 163.5 M172.6 168.5 C168.5 169.7, 165.8 167.8, 165.5 161.2 M164.9 162.8 C165.1 157.5, 163.9 148.5, 165.6 132.4 M163.4 162.8 C165.1 153.9, 164.2 145.1, 163 135 M164 134 C166 127.6, 165.9 126.5, 174.2 125.3 M166.1 133.5 C165.1 129.5, 167.5 124.7, 173.9 125.9 M172 126 C172 126, 172 126, 172 126 M172 126 C172 126, 172 126, 172 126"/><text class="sk-t sk-b" x="371" y="156" font-size="20" text-anchor="start">100 layers</text><text class="sk-t" x="152" y="222" font-size="19.5" text-anchor="end">ByteNet</text><path class="sk-f4" d="M171.8 192L171.79999999999998 192Q179.6 192 179.6 199.8L179.6 228.2Q179.6 236 171.79999999999998 236L171.8 236Q164 236 164 228.2L164 199.8Q164 192 171.8 192Z"/><path class="sk-l4" d="M171.8 192 C171.8 192, 171.8 192, 171.8 192 M171.8 192 C171.8 192, 171.8 192, 171.8 192 M171.8 192 C178.1 193, 180.4 194.7, 181.6 201.8 M173.5 191.7 C175 193.3, 178.2 193.3, 182.1 198.9 M180.8 199.6 C180 207.3, 179 214.3, 181.5 230.1 M180.6 200.6 C179.9 207.8, 179.7 216, 178.9 227.4 M179.6 228.2 C177.5 235.4, 178.7 235.8, 171 236.9 M180.3 229.2 C177.9 233.5, 178.1 238.4, 173.2 236 M171.8 236 C171.8 236, 171.8 236, 171.8 236 M171.8 236 C171.8 236, 171.8 236, 171.8 236 M171.8 236 C166 234.5, 165.9 235.1, 162 229.1 M173.5 234.6 C168.8 234.9, 161.7 233.7, 161.8 230 M163.9 230.2 C163 217.2, 163 207.2, 166 198.7 M164.2 227.4 C163.4 222.9, 163.6 216.1, 164.8 199.5 M164 199.8 C162 194.1, 166.8 193.2, 171.3 193.2 M162.1 198.6 C164.9 194.2, 165.7 193.3, 172.1 189.7 M171.8 192 C171.8 192, 171.8 192, 171.8 192 M171.8 192 C171.8 192, 171.8 192, 171.8 192"/><text class="sk-t sk-b" x="191.6" y="222" font-size="20" text-anchor="start">8 layers</text><text class="sk-t sk-b" x="152" y="288" font-size="19.5" text-anchor="end">self-attention</text><path class="sk-f3" d="M166.5 258L166.5 258Q169 258 169 260.5L169 299.5Q169 302 166.5 302L166.5 302Q164 302 164 299.5L164 260.5Q164 258 166.5 258Z"/><path class="sk-l3" d="M166.5 258 C166.5 258, 166.5 258, 166.5 258 M166.5 258 C166.5 258, 166.5 258, 166.5 258 M166.5 258 C167.6 258.5, 170.1 257.9, 167 259.3 M167.3 257.4 C167.6 256, 171 258.6, 166.9 258.8 M170.5 260.9 C167.2 274.2, 167 290.3, 169.3 301.4 M168.8 261.5 C169.5 269.6, 169.5 278.7, 169.2 299.9 M169 299.5 C168.9 301.5, 169.4 304, 165.8 300.4 M169.6 298.4 C169.6 302.9, 166.4 303.4, 165 301.3 M166.5 302 C166.5 302, 166.5 302, 166.5 302 M166.5 302 C166.5 302, 166.5 302, 166.5 302 M166.5 302 C164.7 302.9, 165.9 301.3, 165.2 299.9 M165 300.6 C162.4 300.1, 162.6 301.3, 163.2 299 M162.9 298.3 C165.3 284.2, 162.1 270.9, 161.9 259.9 M164.9 299.4 C163.1 288.1, 164.2 274.2, 164.4 261 M164 260.5 C162.4 258.9, 166.1 259.9, 167.8 256.7 M162.6 258.5 C164.8 257.3, 167.3 256.9, 165.2 258.4 M166.5 258 C166.5 258, 166.5 258, 166.5 258 M166.5 258 C166.5 258, 166.5 258, 166.5 258"/><text class="sk-t sk-b" x="181" y="288" font-size="20" text-anchor="start">1 step</text></svg><figcaption>In short: how many steps a signal needs between two distant words. The numbers are the last row of the table.</figcaption></figure>

> [!PAPER] · §2
> [![The self-attention paragraph of the Background section, with relating different positions of a single sequence and compute a representation of the sequence highlighted](/img/papers/transformer/p1-background-2.png)](/img/papers/transformer/p1-background-2.png)
>
> **What it says:** "Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence."
>
> **What it means:**
>
> In translation attention, the decoder looks at the encoder: a German word looks at English words. That is attention between two sequences. **Self-attention** turns the look inward. The words of one sentence look at the other words of the same sentence.
>
> Why look inward? Because the meaning of a word depends on its neighbours. "Bank" next to "river" is not "bank" next to "money". After one step of self-attention, the vector of "bank" carries some of the vector of "river". It becomes a vector for "bank in this sentence". That is what "a representation of the sequence" means: one vector for each word, in its context.
>
> The idea was not new. The paper lists earlier uses in reading comprehension, summaries and sentence vectors. The next paragraph of the paper names memory networks, which use attention again and again. The last one says what was new.

> [!DEFINITION] Self-attention
> Attention in which the words of one sequence attend to the words of the same sequence. Each word gets a new vector: a weighted average of the vectors of all the words, with the weights computed from the words themselves. The encoder of the Transformer uses only self-attention to read the input.

> [!PAPER] · §2
> [![The last paragraph of the Background section, with first transduction model relying entirely on self-attention and without using sequence-aligned RNNs or convolution highlighted](/img/papers/transformer/p1-background-3.png)](/img/papers/transformer/p1-background-3.png)
>
> **What it says:** "the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution."
>
> **What it means:**
>
> This sentence states what is new, and it is careful. It starts with "To the best of our knowledge". Attention was not new. Self-attention was not new. What was new is a full translation model, encoder and decoder, with no recurrent layer and no convolution at all.
>
> "Sequence-aligned" is the precise word for the loop. A recurrent network aligns its computation with the order of the words: step 1 for word 1, step 2 for word 2. The Transformer drops this alignment.
>
> But word order still matters in language, and attention by itself ignores it. "dog bites man" and "man bites dog" contain the same words. So the model must get the order from somewhere else. The answer is [position encodings](tr-word-order-from-sines.md), added to each word vector.

> [!TIP] Try it yourself
> Two words are 30 places apart. How many layers does a convolution of width 5 need, one that looks back? And a dilated stack of width 2?
>
> <details><summary>Show the answer</summary>
>
> The convolution reaches $$5 - 1 = 4$$ places for each layer, so it needs $$\lceil 30/4 \rceil = 8$$ layers. The dilated stack needs $$\lceil \log_2 31 \rceil = \lceil 4.95 \rceil = 5$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Convolutional models were already parallel.** Their weakness is reach: each layer sees a small window.
> - **Steps between two words 200 places apart:** a recurrent network needs 200, and a stack of width-3 convolutions 100. A dilated stack needs 8, and self-attention 1.
> - **The price of one-step links is a blur,** because an average loses detail. Multi-head attention works against it.
> - **What was new** is a full translation model with self-attention and no loop or convolution, not attention itself.

## Check yourself

<details><summary>What is the difference between attention in an older translator and self-attention?</summary>

In the older form, a German word looks at English words. In self-attention, the words of one sentence look at each other.

</details>

<details><summary>Why does a dilated stack need so few layers?</summary>

Its gaps double at every layer. So each layer doubles the reach and adds one: 1, 3, 7, 15 places.

</details>

<details><summary>If attention ignores the order of the words, how can the model tell "dog bites man" from "man bites dog"?</summary>

It cannot, unless the order is put into the vectors. The paper adds a position encoding to each word vector.

</details>

**Next:** we open the machine and look at [its two halves](part-2-the-architecture.md).

## The paper and the code

`tx_part1.py` prints the path lengths.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §2 · [ConvS2S](https://arxiv.org/abs/1705.03122) · [ByteNet](https://arxiv.org/abs/1610.10099) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
