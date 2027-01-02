---
title: "One Network Reads, One Network Writes"
label: "Background 2"
order: 2
description: "How two LSTMs translated a sentence in 2014: an encoder, a decoder and one fixed vector between them. We build a small one, and we see why one vector is too small for a long sentence."
covers: "Sutskever et al. 2014; Bahdanau et al. 2015, §1 and §2.1"
date: 2026-10-18
tags: [transformer, rnn, lstm, seq2seq, attention, history]
---

Someone reads you an English sentence once. You may write one short note, and then you must give the sentence in French from the note alone. Ten words are easy. Fifty are not.

The first good neural translators worked like this. This page asks how one network can read a sentence and another can write the answer, and what gets lost between them. The reader and the writer are both **LSTMs**. An [LSTM](background-the-road-to-the-transformer.md#lstm-a-memory-with-gates) reads one word at a time and keeps what it knows in two vectors, the hidden state $$h$$ and the memory cell $$c$$.

## Sequence to sequence: one network reads, one network writes

With LSTMs, translation by one neural network became possible. The idea is to use two LSTMs. The **encoder** reads the source sentence. The **decoder** starts from the encoder's last state and writes the target sentence, one word at a time.

> [!PAPER] Sutskever et al. (2014) · Abstract
> [![The abstract of Sequence to Sequence Learning: one LSTM maps the input to a fixed vector, another LSTM decodes the output from it](/img/papers/transformer/pb-s2s-abstract.png)](/img/papers/transformer/pb-s2s-abstract.png)
>
> **What it says:** "Our method uses a multilayered Long Short-Term Memory (LSTM) to map the input sequence to a vector of a fixed dimensionality, and then another deep LSTM to decode the target sequence from the vector."
>
> **What it means:**
>
> The input sentence can have 5 words or 50. The encoder reads all of them and ends with one vector of a fixed size. In this paper, the vector has 8,000 numbers: 4 layers, each with 1,000 numbers for $$h$$ and 1,000 for $$c$$. The decoder sees only that vector. Everything about the source sentence must fit into it.
>
> The idea is strong because it is general. It does not need rules about grammar or word order. Any task where a sequence goes in and a sequence comes out can use it: translation, summaries, answers to questions. This shape, an encoder and a decoder, is exactly the shape that the Transformer keeps.
>
> Note the phrase "a fixed dimensionality". It is the strength of the design, and it is also its weak point.

> [!PAPER] Sutskever et al. (2014) · Figure 1
> [![Figure 1 of the seq2seq paper: a chain of boxes reads A, B, C, then writes W, X, Y, Z, each output fed back as the next input](/img/papers/transformer/pb-s2s-figure1.png)](/img/papers/transformer/pb-s2s-figure1.png)
>
> **What it says:** The model reads "ABC" and writes "WXYZ", and "the LSTM reads the input sentence in reverse, because doing so introduces many short term dependencies".
>
> **What it means:**
>
> Follow the boxes from left to right. The first three boxes read A, B and C, and they write nothing. Then the special token `<EOS>` (end of sentence) tells the model to start writing. It writes W. Then W goes back in as the next input, and the model writes X, and so on. The model stops when it writes `<EOS>`.
>
> The trick of reading in reverse tells us a lot. If you read "A B C" backwards, A is the last word that the encoder sees, and W is the first word that the decoder writes. In translation, the first source word often matches the first target word. Now they are only one step apart, not three. The authors found that this short distance made training much better. So the distance between two related words was already the problem in 2014.

**The equation of the decoder.** How does a model "write" a sentence? It gives a probability to each possible next word, given the words that it wrote before. The probability of the whole sentence is the product of these steps.

> [!PAPER] Bahdanau et al. (2015) · §2.1
> [![Equations 2 and 3 of the Bahdanau paper: the probability of a translation is a product of the probabilities of each next word](/img/papers/transformer/pb-bah-decoder.png)](/img/papers/transformer/pb-bah-decoder.png)
>
> **What it says:** The decoder is trained to "predict the next word" $$y_{t'}$$ from the vector $$c$$ and all earlier words, so it splits the probability of the translation into "ordered conditionals": $$p(\mathbf{y}) = \prod_t p(y_t \mid y_1, \dots, y_{t-1}, c)$$.
>
> **What it means:**
>
> Translation becomes a chain of small guesses. Read the equation as a game. The model sees $$c$$ and writes the first word, with some probability. Then it sees $$c$$ and the first word, and it writes the second word. The symbol $$\prod$$ multiplies the probabilities of all the steps.
>
> Take "le chat noir". Suppose the model gives "le" a probability of 0.9, then "chat" 0.7, then "noir" 0.6. The probability of these three words is $$0.9 \times 0.7 \times 0.6 = 0.378$$. Training makes $$-\log$$ of this number small. Here $$-\log 0.378 = 0.97$$, which is the sum of $$-\log$$ of the three steps. To end the sentence, the model must also predict the end token, which adds one more factor.
>
> The same kind of loss trains the GPT models and the Transformer's decoder, which [softens the target a little](tr-dropout-and-label-smoothing.md). What changes between the models is *how* each step computes its probability, not this equation.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="The encoder reads the, black, cat and leaves one note of a fixed size. The decoder writes le, chat, noir from that note alone."><text class="sk-t sk-c1 sk-b" x="130" y="28" font-size="20" text-anchor="middle">the encoder reads</text><text class="sk-t sk-c2 sk-b" x="470" y="28" font-size="20" text-anchor="middle">the decoder writes</text><path class="sk-f1" d="M26 48L106 48Q118 48 118 60L118 94Q118 106 106 106L26 106Q14 106 14 94L14 60Q14 48 26 48Z"/><path class="sk-l1" d="M23.8 46.6 C43.9 48.8, 58.1 48.5, 104.3 46.6 M25.4 47.8 C52.9 48.7, 82.6 48.7, 105.9 47.2 M106 48 C113.1 46.6, 117.7 51.7, 118.5 61.7 M106.7 48.6 C116.4 47.5, 118.5 51.7, 118.7 62.2 M118 61.9 C118.6 72.4, 119.2 81.2, 117.6 96 M117.3 60.1 C117 69.6, 118.3 77.5, 118.4 94.9 M118 94 C116.6 101.7, 113.1 105.9, 104.7 108.2 M119.3 94.6 C116.9 100.7, 111.5 107, 103.7 103.7 M106.2 105.5 C77.8 107.3, 46 105.6, 28.2 107.3 M105 107 C87.1 105.7, 66.9 106.1, 27 105.8 M26 106 C19.6 107.8, 16 101.5, 12.3 92.6 M27.5 104.3 C18.5 108.1, 13 103.1, 16.3 95.2 M13.6 95.7 C16.1 81, 15.7 73.4, 14.4 61.3 M13.5 92.9 C13.4 80.7, 13.9 69.1, 14.3 60.6 M14 60 C14.7 53.7, 18.5 46.4, 27.3 46 M14.8 61.6 C15.5 51.3, 18.8 48.8, 27.6 49.7 M26 48 C26 48, 26 48, 26 48 M26 48 C26 48, 26 48, 26 48"/><text class="sk-t sk-b" x="66" y="83.8" font-size="20" text-anchor="middle">the</text><path class="sk-l1" d="M122.9 78.9 C141.7 86.8, 163.9 99.2, 221.6 135.3 M121.8 76 C159 97, 195.2 119.7, 222.4 132.9"/><path class="sk-l1" d="M221.9 134.3 C219.8 133.4, 216.4 134.3, 209.3 134.1 M222.1 134.1 C216.9 133.8, 212.1 134.3, 209.3 134.6"/><path class="sk-l1" d="M221.4 133.9 C220.2 132.3, 219.6 129.7, 214.9 123.4 M222.2 133.9 C220.3 131.2, 219.2 128.9, 215.3 122.9"/><path class="sk-f1" d="M26 132L106 132Q118 132 118 144L118 178Q118 190 106 190L26 190Q14 190 14 178L14 144Q14 132 26 132Z"/><path class="sk-l1" d="M27.6 130.5 C42.5 132.6, 60 132.8, 105.2 132.3 M27 133 C45.7 132.3, 64.6 132, 105.6 132.3 M106 132 C115.1 133, 118.8 136.1, 120 146 M107.7 131.7 C112 133.3, 116.6 134.7, 120.5 143.1 M119.2 143.8 C118.3 152.8, 117.4 161.1, 119.9 179.9 M119 144.8 C118.3 153.6, 118.1 163.4, 117.3 177.2 M118 178 C115.9 188, 115.7 189.8, 105.2 190.9 M118.7 179 C116.3 186.1, 115.1 192.4, 107.4 190 M104.4 188.6 C83.1 192.7, 65.8 191.9, 28.2 188.8 M106.9 191 C74.7 191, 44.8 190.1, 25.3 190.3 M26 190 C17.4 188.5, 15.9 187.7, 12 178.9 M27.7 188.6 C20.2 188.9, 11.7 186.3, 11.8 179.8 M13.9 180 C13 164.9, 13 152.8, 16 142.9 M14.2 177.2 C13.5 171.6, 13.6 163.5, 14.8 143.7 M14 144 C12 135.5, 18.2 133.2, 25.5 133.2 M12.1 142.8 C14.9 135.6, 17.1 133.3, 26.3 129.7 M26 132 C26 132, 26 132, 26 132 M26 132 C26 132, 26 132, 26 132"/><text class="sk-t sk-b" x="66" y="167.8" font-size="20" text-anchor="middle">black</text><path class="sk-l1" d="M122.3 162.7 C140.1 159.5, 161.4 158.7, 222.5 148.6 M121.1 161.2 C147.9 158.8, 173.2 155, 222 150"/><path class="sk-l1" d="M221.7 150.2 C219.8 151.3, 218.1 153.8, 212.3 158.3 M221.8 149.8 C219 152.4, 215.9 154, 211.8 157.8"/><path class="sk-l1" d="M221.2 149.8 C220.3 148.2, 216.6 148.5, 209.8 144.4 M222 150.3 C218.1 148.4, 215 146.8, 210.5 144.4"/><path class="sk-f1" d="M26 216L106 216Q118 216 118 228L118 262Q118 274 106 274L26 274Q14 274 14 262L14 228Q14 216 26 216Z"/><path class="sk-l1" d="M26.9 214.3 C41.1 218.6, 57.6 214.9, 106.1 218.1 M26.3 216 C52.3 215.7, 76.5 215.1, 105.2 215.2 M106 216 C112.7 215, 119.9 220.5, 117.2 226 M104.3 214.7 C112.7 214.1, 119.8 217.8, 117.2 229.1 M116 230.2 C118.9 240, 116.4 250.1, 117.8 263.8 M118.6 227.3 C118.7 237.6, 119.3 247, 118.5 261.7 M118 262 C119.5 269.9, 113.9 273.7, 105.7 273.7 M118.2 263.4 C115.6 271.5, 113.7 272.6, 106.1 276.2 M107 276.1 C76.7 271.6, 49.2 271.7, 28.1 274.8 M106.7 274.9 C80.5 274.1, 54.8 274.1, 25.9 274.8 M26 274 C19.5 273.5, 15.8 269.6, 16.1 260.9 M28 272.9 C16.9 274.8, 15.4 269.5, 12.4 264.5 M14.3 260 C14.3 255.6, 14.7 245.8, 13.1 228.9 M14.8 261.5 C14.9 253.4, 14.7 244.3, 13.1 228.9 M14 228 C13.6 221.7, 17.9 215.7, 28.1 216 M13.8 228.3 C14.4 220, 20.5 217.8, 25 214.7 M26 216 C26 216, 26 216, 26 216 M26 216 C26 216, 26 216, 26 216"/><text class="sk-t sk-b" x="66" y="251.8" font-size="20" text-anchor="middle">cat</text><path class="sk-l1" d="M121.7 246.6 C143.3 229.5, 163.4 211.2, 223.4 166.3 M122.7 244.2 C156.9 218.2, 191.4 192.1, 221.7 164.9"/><path class="sk-l1" d="M221.4 166.2 C220.5 168.3, 219.6 170.3, 216.8 177.6 M222.4 166.2 C220.1 170.3, 218.5 174.9, 217.5 178.5"/><path class="sk-l1" d="M222.6 165.7 C219.5 166, 216.8 166.3, 209 168.1 M221.7 165.9 C217.4 166.6, 212.3 167.1, 209.3 167.9"/><path class="sk-fbad" d="M240 92L360 92Q372 92 372 104L372 196Q372 208 360 208L240 208Q228 208 228 196L228 104Q228 92 240 92Z"/><path class="sk-lbad sk-hatch" d="M231.1 94.9 C231.1 94.9, 231.1 94.9, 231.1 94.9 M231.1 94.9 C231.1 94.9, 231.1 94.9, 231.1 94.9 M229.2 111.1 C237 104.8, 237.7 99.3, 244.4 93.1 M229.9 108.9 C234.6 105.3, 236.5 102.5, 242.6 95.4 M232.5 124.4 C235.6 114.9, 244 107.8, 255.2 97.4 M230.7 122.2 C236.1 114.6, 242.5 107.4, 254.4 96.1 M232.3 137.4 C244.8 119, 258.7 102.6, 266.5 93.8 M231.6 135.2 C243.8 122.2, 255.4 110, 267.2 94.9 M229.2 148.6 C246.6 136.9, 256.5 119.7, 279.1 94.9 M229.9 149.5 C241.8 140.5, 250.8 127.8, 278.5 94.6 M232.9 165.4 C245.4 147.5, 257.6 132.4, 290.2 96.4 M231.1 164.1 C253.7 138.1, 276.3 111.3, 291.2 95.6 M230.8 175.4 C258.6 145.7, 281.7 114.6, 302.2 96.1 M231.8 177.4 C254.4 151.4, 275.4 126.7, 303.2 95.3 M230.8 192.8 C252.5 170.5, 270.1 148.3, 313.6 95.3 M231.1 192 C260.7 156.4, 293.1 119.8, 313.7 93.7 M231.3 205.5 C260.7 171, 292.9 135.1, 327.8 95.8 M231.1 205.4 C255.8 174.1, 282.2 142.8, 326 95.3 M238.4 211.2 C259.7 186.8, 280.4 164.5, 337.5 93.9 M237.5 209.7 C269.6 170.4, 303.9 131.5, 338.9 94.2 M248.3 211.5 C277.8 177, 311.1 140.4, 352.1 94.3 M250.8 211.2 C286.7 169.8, 321.5 128.5, 350.7 94.7 M260.4 213.1 C299.7 168, 335 126.7, 360.5 95.6 M260.5 210.8 C293.1 174.4, 325.6 136.9, 361.5 94.7 M274.5 211.8 C313 166.6, 346 123.7, 372.3 98.5 M272.6 211.1 C309 170.5, 346.6 128.3, 371.2 98.5 M287.2 212.1 C309 183.5, 337.1 152.4, 372 109.7 M286.3 210.8 C303.2 189.4, 322.2 168.1, 371.4 111.7 M298.1 212.7 C325.8 176.2, 353.7 141.9, 370.1 122.9 M298.3 211.6 C319.2 184.8, 341.8 157.9, 372.9 125.4 M310.2 212.2 C322.2 193.1, 336 177.8, 372.7 138.2 M310.1 210.8 C327.7 191.8, 343.5 171.7, 371.1 138.5 M320 210.5 C339.3 191, 357.4 168.9, 371.8 151.7 M321.3 209.9 C337.9 191.1, 353.1 171, 372.2 151.5 M331.3 210 C346.6 192.6, 361.7 178.7, 371.8 167.7 M332.2 211.4 C341.4 199.3, 353 188.3, 371.7 165.9 M343.6 210.2 C350.9 205.3, 356 197, 370.1 182.1 M344.3 210.5 C354.9 198.6, 363.8 187.3, 372.7 180.7 M358 211.9 C361.6 206.6, 366.5 200.5, 371.5 191.9 M357.4 211.8 C361 207.6, 363.7 203.3, 372.2 193.3"/><path class="sk-lbad" d="M239.1 93.4 C263.6 94.9, 286.7 92.8, 357.9 94 M240 92.3 C267 91.8, 295.3 92.4, 359.3 92.1 M360 92 C367 92.8, 370.9 96, 373.1 103.5 M358.5 94 C368.8 93.7, 370.2 93.9, 373.5 106.3 M371.6 104.7 C369.8 138.5, 370.9 177, 372.5 197.7 M371 104.2 C372.6 126.6, 374.1 150.7, 372.3 195.2 M372 196 C370.3 204.6, 370 209.9, 360.3 208.3 M371.5 195.6 C371.4 203.5, 368.5 207, 360.9 206.8 M362 210.1 C326.9 207.7, 293.8 207.9, 242.1 206.9 M359.8 208.8 C326 208.7, 289.3 208.6, 239.5 207.3 M240 208 C231.8 206.6, 229.7 204.2, 228.6 196.7 M238.9 207.2 C233 210, 229 202.5, 228.4 196.8 M227.7 195.5 C227.8 175.4, 229.8 152.4, 229 103 M228 196.5 C228.4 158.8, 226.7 123.3, 227.1 104.9 M228 104 C229.7 96.1, 232.6 90.8, 242.1 92.8 M230 105.1 C227.7 95.1, 231.1 91.9, 241.2 94.4 M240 92 C240 92, 240 92, 240 92 M240 92 C240 92, 240 92, 240 92"/><text class="sk-t sk-b" x="300" y="131.2" font-size="20" text-anchor="middle">one note</text><text class="sk-t sk-cq" x="300" y="156.8" font-size="19.5" text-anchor="middle">always the</text><text class="sk-t sk-cq" x="300" y="182.4" font-size="19.5" text-anchor="middle">same size</text><path class="sk-f2" d="M494 48L574 48Q586 48 586 60L586 94Q586 106 574 106L494 106Q482 106 482 94L482 60Q482 48 494 48Z"/><path class="sk-l2" d="M491.8 48.3 C511.4 48.2, 526.3 47.4, 573.3 48.3 M494.4 47.5 C513 48, 533.5 48, 573.8 47.8 M574 48 C583.7 48.3, 585.2 51, 587.5 60.7 M576 49.8 C584.2 46.4, 587.5 51, 588 61.5 M585.9 61.3 C586.9 72.3, 584.3 82.7, 584.9 95.7 M586 60.4 C586.2 66.2, 585.6 73.9, 584.9 94.4 M586 94 C586.3 101, 583.6 105.6, 574.4 108.2 M585.4 95.9 C587.7 103.1, 579.6 104.1, 572.1 104.1 M574.5 104.5 C549 107.9, 526.5 107.2, 496.1 105.4 M573.2 106.8 C547 105, 522.8 104, 494.7 105.4 M494 106 C486.4 107.1, 483.6 100.5, 481.4 94.2 M494.1 105.3 C487.5 107.2, 484 100.3, 483.8 92.5 M480.7 94.7 C483.9 79.7, 482.7 68.5, 483.3 59.5 M482.7 92.9 C481 83.4, 482.5 73.7, 482.9 59.5 M482 60 C484.1 52.7, 487.6 47.5, 493.5 46.3 M480 60.4 C481.5 49.9, 488.4 45.5, 493.6 48.1 M494 48 C494 48, 494 48, 494 48 M494 48 C494 48, 494 48, 494 48"/><text class="sk-t sk-b" x="534" y="83.8" font-size="20" text-anchor="middle">le</text><path class="sk-l2" d="M376.9 133.1 C394.7 122.9, 418.1 111.8, 478.6 75.5 M376.8 134.9 C404.3 118.9, 432 103, 478.3 76.5"/><path class="sk-l2" d="M477.9 76.3 C477 78.8, 475.1 81.6, 472.2 88.7 M477.6 77 C476.2 80.6, 474.3 83.4, 471.8 88"/><path class="sk-l2" d="M477.4 77.4 C474.7 77.7, 473 77, 464.6 76.4 M477.8 76.7 C473.8 77, 469.5 77, 464.6 76.2"/><path class="sk-f2" d="M494 132L574 132Q586 132 586 144L586 178Q586 190 574 190L494 190Q482 190 482 178L482 144Q482 132 494 132Z"/><path class="sk-l2" d="M495.6 132.1 C510 134.2, 528.2 133.8, 574.2 134 M493.8 132.7 C521.8 131.5, 547.6 131.3, 573.4 132.9 M574 132 C581.3 130.3, 586.3 135.4, 584.6 145 M572.6 132.8 C579.8 132.3, 585.7 134, 584.7 142.4 M587.1 143.2 C587.5 152.7, 587.8 162.6, 587.2 179.6 M585.5 145.1 C586.6 152.4, 586.8 159.8, 586.1 178.9 M586 178 C585.6 187.3, 581.8 189.6, 574.9 190.9 M584.8 175.9 C587.1 188.5, 583.2 189.4, 575.8 190.4 M572.7 192 C542.7 188.9, 509.9 189.1, 496.1 191.3 M572.9 190.8 C552.8 190.3, 530.6 190.2, 493.1 189.9 M494 190 C484.1 192.1, 483.5 186.7, 481.1 176.1 M494.3 189.6 C484.1 188, 482.7 188.5, 484.4 177.1 M481.1 179 C480.8 170.5, 480 161.5, 480.4 145.5 M481.1 177.2 C482.4 165.3, 481.3 154.5, 481.2 144.8 M482 144 C481.4 134.5, 487.3 130, 496.1 133.5 M481.7 146 C480.9 134.2, 486.7 130, 492.3 133.1 M494 132 C494 132, 494 132, 494 132 M494 132 C494 132, 494 132, 494 132"/><text class="sk-t sk-b" x="534" y="167.8" font-size="20" text-anchor="middle">chat</text><path class="sk-l2" d="M376.3 149 C398.2 152.1, 416.1 155.2, 479.5 161.2 M376.1 149.9 C412.6 153.8, 447.5 156.8, 477.9 161.6"/><path class="sk-l2" d="M477.7 160.2 C475.4 161.8, 473.6 163.6, 465.6 165.9 M478.2 160.7 C473.5 163, 469.2 165.3, 466.3 166.6"/><path class="sk-l2" d="M477.2 161.4 C476.3 158.9, 473.2 158.5, 467.6 153.5 M478.3 161.2 C473.6 157.7, 469.5 154.6, 467.9 153.2"/><path class="sk-f2" d="M494 216L574 216Q586 216 586 228L586 262Q586 274 574 274L494 274Q482 274 482 262L482 228Q482 216 494 216Z"/><path class="sk-l2" d="M494.9 215.9 C508.6 218, 525.8 218.1, 575.1 215.3 M493.1 215.6 C512.4 215, 529.6 214.4, 573.1 215.8 M574 216 C583.4 216.6, 587.4 219.9, 586.2 229.3 M573.6 215.9 C580.5 218.1, 583.8 222.2, 586.5 228.4 M583.9 229.5 C588.1 239.9, 586.8 251.7, 585.1 263.5 M585.1 227.5 C585.7 236.4, 586.6 243.4, 585 261.3 M586 262 C584.8 269.2, 580 273.5, 575.4 273.6 M584.3 260.3 C586.5 268.9, 581.8 274.7, 574.4 271.6 M575.3 275.1 C552.4 274.3, 529.7 275.3, 496.1 272.9 M574.9 274.7 C558.6 273.5, 540.5 274.2, 493.6 274.4 M494 274 C486.3 272.8, 483.4 268.6, 480.7 262.5 M494.6 273.8 C485.9 273.9, 481.4 271.7, 480 261.8 M481.4 263.4 C482.1 250, 481.7 240.9, 482 227.1 M481.8 261.6 C482.5 249.4, 483.3 235.3, 481.7 227.9 M482 228 C483 220.7, 487 216.8, 494.3 216.4 M483.4 227.1 C480.4 218.6, 485 214.4, 496.1 218.1 M494 216 C494 216, 494 216, 494 216 M494 216 C494 216, 494 216, 494 216"/><text class="sk-t sk-b" x="534" y="251.8" font-size="20" text-anchor="middle">noir</text><path class="sk-l2" d="M375.7 164.8 C397 184, 418.2 196.8, 476 246.9 M375.5 167 C400.9 184.4, 424.8 204.4, 477.5 244.5"/><path class="sk-l2" d="M477.4 245.7 C474.7 244.7, 472.3 243.8, 464.9 243.5 M478 245.1 C474.5 244.2, 471.5 244, 465.1 243.2"/><path class="sk-l2" d="M478.6 245.3 C476.9 242.3, 476.1 239.6, 473.5 232.3 M478.1 244.8 C476.3 241.2, 475.3 238.5, 473.5 232.5"/><text class="sk-t" x="300" y="318" font-size="20" text-anchor="middle">3 words or 50: the note does not grow.</text></svg><figcaption>In short: the encoder reads three words and leaves one note of a fixed size. The decoder writes from that note alone, and each word that it writes goes back in.</figcaption></figure>

### Sequence to sequence in code

To see the whole machine work, we need a task that a laptop can learn in half a minute. Ours is to reverse a list of digits: "3 1 4" goes in, and "4 1 3" must come out. It looks easy, but it has the hard part of translation. The decoder must write the first output before it has seen anything except the encoder's summary, and the first output is the *last* input.

The vocabulary has 12 tokens: the digits 0 to 9, a start token (10) and an end token (11). We trained a small model with the library's `nn.LSTM` for 2,500 steps. Then we wrote the two loops of Sutskever et al. by hand, with [our `lstm_cell`](background-the-road-to-the-transformer.md#the-lstm-cell-in-code) and the trained weights:

```python
def greedy_ours(model, src, max_len=30):
    """Method 1: encoder and decoder loops written out, with our lstm_cell and the model's weights."""
    Wi, Wh, bb = model.enc.weight_ih_l0, model.enc.weight_hh_l0, model.enc.bias_ih_l0 + model.enc.bias_hh_l0
    h = c = torch.zeros(1, model.H)
    for t in range(src.shape[1]):                       # the encoder: one digit per step, in order
        h, c, _ = lstm_cell(model.emb(src[:, t]), h, c, Wi, Wh, bb)
    Di, Dh, db = model.dec.weight_ih, model.dec.weight_hh, model.dec.bias_ih + model.dec.bias_hh
    y, out = torch.tensor([BOS]), []
    for _ in range(max_len):                            # the decoder: write, then feed the word back in
        h, c, _ = lstm_cell(model.emb(y), h, c, Di, Dh, db)
        y = (h @ model.out.weight.T + model.out.bias).argmax(-1)     # the most likely next token
        if y.item() == EOS:
            break
        out.append(y.item())
    return out, h
```

Read it as two loops. The first loop is the encoder. It reads one digit per step, and it throws away every state except the last pair `h, c`. That pair plays the role of the one fixed vector of the 2014 paper: here, 64 + 64 numbers. (Careful with the letter: `c` in the code is the memory cell of the LSTM, and $$c$$ in the equation is the whole note.)

The second loop is the decoder. It starts from that pair and the start token. At each step, it turns `h` into 12 scores, picks the best token with `argmax`, and feeds that token back in as the next input. It stops when it writes the end token.

> [!DEFINITION] Greedy decoding
> Writing an output by taking the single most likely token at each step and never going back. It is the fastest way to decode. **Beam search**, which the Transformer paper uses, keeps several candidate sentences at each step and picks the best complete one.

Method 2 is the same loop with the library's layers: `nn.LSTM` reads the whole input in one call, and `nn.LSTMCell` takes the decoder steps.

```python
def greedy_lib(model, src, max_len=30):
    """Method 2: the same loop with nn.LSTM for the encoder and nn.LSTMCell for the decoder."""
    _, (h, c) = model.enc(model.emb(src))
    h, c = h[0], c[0]
    y, out = torch.tensor([BOS]), []
    for _ in range(max_len):
        h, c = model.dec(model.emb(y), (h, c))
        y = model.out(h).argmax(-1)
        if y.item() == EOS:
            break
        out.append(y.item())
    return out, h
```

```text
== 5. A tiny sequence-to-sequence model: reverse a list of digits
  encoder LSTM 16 -> 64, decoder LSTM cell 16 -> 64, output 64 -> 12; 42,956 weights
  trained 2,500 steps of 64 lists, lengths 3 to 12, teacher forcing; last loss 0.004; 29 s on the CPU
  input  [3, 1, 4, 1, 5, 9, 2, 6]
  ours   [6, 2, 9, 5, 1, 4, 1, 3]
  nn.LSTM / nn.LSTMCell [6, 2, 9, 5, 1, 4, 1, 3]; same tokens: True; max |h ours - h library| 6.6e-07
```

The model reversed the 8 digits correctly, and both versions wrote the same tokens. Their last states differ by less than one millionth, which is rounding in 32-bit numbers. Note one fact about `nn.LSTM`: it reads the whole input in one call, but inside it still takes the 8 steps in order. A faster library does not remove the chain.

During training, we did not use these loops for the decoder. We gave it the correct earlier digits at each step, not its own guesses. This is called **teacher forcing**, and [a later page](tr-teacher-forcing-and-writing.md) shows why it matters so much for the Transformer.

## The bottleneck: one vector for the whole sentence

> [!PAPER] Bahdanau et al. (2015) · §1
> [![The paragraph that names the problem: all the information of the source sentence must be compressed into one fixed-length vector](/img/papers/transformer/pb-bah-issue.png)](/img/papers/transformer/pb-bah-issue.png)
>
> **What it says:** The network must "compress all the necessary information of a source sentence into a fixed-length vector". The authors report earlier measurements that the performance of a basic encoder-decoder "deteriorates rapidly as the length of an input sentence increases".
>
> **What it means:**
>
> Imagine that you must translate a long paragraph, but you can read it only once. Then you must close the book and write the translation from a note of 30 words. For a short sentence, the note is enough. For a long sentence, you forget details, and the translation gets worse.
>
> This is the fixed-length vector. It has the same size for a sentence of 5 words and a sentence of 50 words. A longer sentence has more information, but the vector cannot grow. The authors suspected that this hurts long sentences, and their measurements fit the idea. It is not a law. Sutskever's large model, with 8,000 numbers and the reversed input, lost little on long sentences.

We measured this drop on the digit task too. The same small model got every list of 4 digits right, but only 19.2% of the lists of 12 digits. Its note has $$64 + 64 = 128$$ numbers, for 4 digits and for 12. In principle, 128 numbers could hold 12 digits, which are only about 40 bits. But this small model did not learn to pack them in our training. [The next page](tr-the-first-attention.md#the-same-drop-on-our-digit-task) shows the full table, next to the repair.

> [!TIP] Try it yourself
> A model gives the three words of a translation the probabilities 0.5, 0.8 and 0.5. What is the probability of these three words, and what is their loss?
>
> <details><summary>Show the answer</summary>
>
> The product is $$0.5 \times 0.8 \times 0.5 = 0.2$$. The loss is $$-\log 0.2 = 1.61$$. You also get it as the sum $$0.69 + 0.22 + 0.69 = 1.60$$; the small difference is rounding.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **The encoder reads, the decoder writes.** Each is an LSTM, and the decoder starts from the last state of the encoder.
> - **A sentence is a chain of small guesses.** Its probability is the product of the probabilities of its words, and training makes the sum of $$-\log$$ small.
> - **Everything passes through one vector of a fixed size.** It does not grow with the sentence, so long sentences are harder.
> - **The Transformer keeps this shape,** an encoder and a decoder, and it keeps the loss. It removes the single vector.

## Check yourself

<details><summary>When does the decoder stop?</summary>

When it writes the end token, `<EOS>`. Nobody tells it the length in advance.

</details>

<details><summary>Why did it help to read the source sentence in reverse?</summary>

The first source word often matches the first target word. In reverse order they are close together, so the signal has a short way to travel.

</details>

<details><summary>Is a bigger vector a full repair?</summary>

It helps, but its size is still fixed while sentences grow, and the model must learn to pack and unpack it. Attention keeps one vector for each word instead.

</details>

**Next:** the decoder may [look back at every word](tr-the-first-attention.md), and the note is no longer the only thing it has.

## The paper and the code

`tx_partb_scratch.py` trains the digit model and holds both versions of the loop.

[Sutskever et al. 2014](https://arxiv.org/abs/1409.3215) · [Bahdanau et al. 2015](https://arxiv.org/abs/1409.0473) · [Paper (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762) · [Our code for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

