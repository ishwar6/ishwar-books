---
title: "The Road to the Transformer"
label: Background
description: "How machines translated sentences before 2017: recurrent networks, LSTMs, sequence to sequence and the first attention. Each idea fixed a problem, and each one left the problem that the Transformer solves. With small runs you can check."
covers: "Sutskever et al. 2014, Bahdanau et al. 2015, Luong et al. 2015, Wu et al. 2016, Gehring et al. 2017"
date: 2026-10-18
tags: [transformer, rnn, lstm, seq2seq, attention, history]
---

The Transformer paper is short because it assumes that you know the models before it. It answers their problems, but it does not explain those problems. This page tells that story, so that each choice in the paper has a reason.

The story has one main question: how do you turn a sentence into another sentence? Each model below gave a better answer, and each one left a problem for the next.

<figure class="fig"><svg viewBox="0 0 760 204" role="img" aria-label="Timeline: LSTM 1997, sequence to sequence 2014, attention 2015, GNMT 2016, ConvS2S 2017 and the Transformer 2017."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="axis" x1="40.0" y1="96.0" x2="735.0" y2="96.0" marker-end="url(#ah)"/><circle class="s1" cx="75" cy="96" r="8"/><text class="t-title" x="75.0" y="40.0" text-anchor="middle">1997</text><text class="t-note" x="75.0" y="64.0" text-anchor="middle">LSTM</text><text class="t-muted" x="75.0" y="124.0" text-anchor="middle">a memory that</text><text class="t-muted" x="75.0" y="141.0" text-anchor="middle">lasts longer</text><circle class="s1" cx="197" cy="96" r="8"/><text class="t-title" x="197.0" y="40.0" text-anchor="middle">2014</text><text class="t-note" x="197.0" y="64.0" text-anchor="middle">Seq2seq</text><text class="t-muted" x="197.0" y="124.0" text-anchor="middle">sentence in,</text><text class="t-muted" x="197.0" y="141.0" text-anchor="middle">one vector, out</text><circle class="s2" cx="319" cy="96" r="8"/><text class="t-title" x="319.0" y="40.0" text-anchor="middle">2015</text><text class="t-note" x="319.0" y="64.0" text-anchor="middle">Attention</text><text class="t-muted" x="319.0" y="124.0" text-anchor="middle">look back at</text><text class="t-muted" x="319.0" y="141.0" text-anchor="middle">every word</text><circle class="s1" cx="441" cy="96" r="8"/><text class="t-title" x="441.0" y="40.0" text-anchor="middle">2016</text><text class="t-note" x="441.0" y="64.0" text-anchor="middle">GNMT</text><text class="t-muted" x="441.0" y="124.0" text-anchor="middle">16 LSTM layers,</text><text class="t-muted" x="441.0" y="141.0" text-anchor="middle">6 days, 96 GPUs</text><circle class="s2" cx="563" cy="96" r="8"/><text class="t-title" x="563.0" y="40.0" text-anchor="middle">2017</text><text class="t-note" x="563.0" y="64.0" text-anchor="middle">ConvS2S</text><text class="t-muted" x="563.0" y="124.0" text-anchor="middle">no recurrence,</text><text class="t-muted" x="563.0" y="141.0" text-anchor="middle">convolutions</text><circle class="s3" cx="685" cy="96" r="8"/><text class="t-title" x="685.0" y="40.0" text-anchor="middle">2017</text><text class="t-note" x="685.0" y="64.0" text-anchor="middle">Transformer</text><text class="t-muted" x="685.0" y="124.0" text-anchor="middle">attention only,</text><text class="t-muted" x="685.0" y="141.0" text-anchor="middle">all at once</text><rect class="s1" x="40" y="181" width="10" height="10" rx="2"/><text class="t-tick" x="56.0" y="190.0" text-anchor="start">recurrent models (one step at a time)</text><rect class="s2" x="344.40000000000003" y="181" width="10" height="10" rx="2"/><text class="t-tick" x="360.4" y="190.0" text-anchor="start">steps toward parallel</text><rect class="s3" x="533.6" y="181" width="10" height="10" rx="2"/><text class="t-tick" x="549.6" y="190.0" text-anchor="start">the Transformer</text></svg><figcaption>From 1997 to 2017. Recurrent models read a sentence one word at a time. Attention (2015) let the model look back at every word. ConvS2S and the Transformer (2017) removed the one-word-at-a-time reading, so a computer can process all the words at once.</figcaption></figure>

## The task: a sentence in, a sentence out

In 2014, the test problem of the field was **machine translation**. You give the model an English sentence, "the black cat", and it must write the French sentence, "le chat noir".

This is hard for a normal neural network. A normal network takes an input of a fixed size and gives an output of a fixed size. But sentences have different lengths. The French sentence can also have a different length from the English one, and its words can be in a different order. "Black cat" becomes "chat noir": the colour comes after the noun.

> [!DEFINITION] Token
> One unit of text that the model reads or writes. In the papers on this page, a token is usually one word. A model changes each token into a vector (a list of numbers) before it does any calculation.

> [!DEFINITION] Sequence
> An ordered list of tokens, such as the words of a sentence. The order is important: "dog bites man" and "man bites dog" have the same words and a different meaning.

## Recurrent networks: read one word at a time

The first good answer was the **recurrent neural network** (RNN). An RNN reads the sentence from left to right, one token at each step. It keeps a vector called the **hidden state**. At each step, it mixes the new token into the hidden state. After the last token, the hidden state holds a summary of the whole sentence.

> [!DEFINITION] Hidden state
> The vector that an RNN carries from one step to the next. It is the memory of the network. Everything that the network knows about the words so far must be in this vector.

> [!PAPER] Bahdanau et al. (2015) · §2.1
> [![The RNN equation: the hidden state at time t is a function of the input at time t and the hidden state before it](/img/papers/transformer/pb-bah-rnn.png)](/img/papers/transformer/pb-bah-rnn.png)
>
> **What it says:** "The most common approach is to use an RNN such that $$h_t = f(x_t, h_{t-1})$$", where $$h_t$$ is "a hidden state at time t". The vector $$c$$ is made from the hidden states, and Sutskever et al. "used an LSTM as f".
>
> **What it means:**
>
> Think of a person who reads a sentence through a small window that shows only one word. After each word, the person updates a short note in their head. The new note depends on two things only: the word in the window now, and the note from before. That is the whole equation. $$x_t$$ is the word now, $$h_{t-1}$$ is the old note, and $$h_t$$ is the new note.
>
> Look at what the equation forces. To compute $$h_{10}$$, you need $$h_9$$. To compute $$h_9$$, you need $$h_8$$, and so on back to the first word. You cannot compute step 10 before step 9 is done. This chain is the reason RNNs are slow on modern hardware, and it is the chain that the Transformer breaks.
>
> The vector $$c$$ is what the encoder gives to the decoder. In the oldest models, $$c$$ was the last hidden state, $$h_T$$. Keep this in mind, because it becomes the main problem below.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="A recurrent network reads three words. Each word updates one note, and each note waits for the note before it."><text class="sk-t sk-b" x="300" y="28" font-size="22" text-anchor="middle">one note, updated word by word</text><path class="sk-f1" d="M32 66L158 66Q170 66 170 78L170 146Q170 158 158 158L32 158Q20 158 20 146L20 78Q20 66 32 66Z"/><path class="sk-l1" d="M29.8 64.6 C59.1 67.1, 82.5 66.8, 156.3 64.6 M31.4 65.8 C75 67.3, 120.7 67.3, 157.9 65.2 M158 66 C165.1 64.6, 169.7 69.7, 170.5 79.7 M158.7 66.6 C168.4 65.5, 170.5 69.7, 170.7 80.2 M170 79.9 C170.8 100.8, 171.4 120.2, 169.6 148 M169.3 78.1 C168.7 96.7, 170 113.8, 170.4 146.9 M170 146 C168.6 153.7, 165.1 157.9, 156.7 160.2 M171.3 146.6 C168.9 152.7, 163.5 159, 155.7 155.7 M158.2 157.5 C113 159.7, 64.4 158, 34.2 159.3 M157 159 C127.9 157.5, 96.6 157.9, 33 157.8 M32 158 C25.6 159.8, 22 153.5, 18.3 144.6 M33.5 156.3 C24.5 160.1, 19 155.1, 22.3 147.2 M19.6 147.7 C22.1 121.7, 21.7 102.8, 20.4 79.3 M19.5 144.9 C19.1 120.1, 19.6 95.9, 20.3 78.6 M20 78 C20.7 71.7, 24.5 64.4, 33.3 64 M20.8 79.6 C21.5 69.3, 24.8 66.8, 33.6 67.7 M32 66 C32 66, 32 66, 32 66 M32 66 C32 66, 32 66, 32 66"/><text class="sk-t sk-b" x="95" y="106" font-size="20" text-anchor="middle">note 1</text><text class="sk-t sk-cq" x="95" y="131.6" font-size="19.5" text-anchor="middle">the</text><path class="sk-f2" d="M62 222L128 222Q140 222 140 234L140 260Q140 272 128 272L62 272Q50 272 50 260L50 234Q50 222 62 222Z"/><path class="sk-l2" d="M62.9 223.9 C74.6 220.7, 90.1 221.6, 127.6 223.3 M61.8 221 C87 221.1, 110.6 222.7, 128.4 220.9 M128 222 C137.8 220.1, 140 224.7, 140.9 232.5 M127.8 222.4 C134.8 223.2, 138.8 226.7, 141.1 235.4 M140.3 232.1 C138.5 240.8, 139.8 246.9, 138 262 M140.3 234.3 C140.1 240.1, 139.4 244.5, 139 259.9 M140 260 C140.7 266, 134.6 274.1, 126.8 271.7 M141.1 258.5 C141.3 268.3, 135.7 272.1, 127.9 274 M126.6 272.4 C102.6 271.6, 75.9 273.4, 64.2 273.7 M128.6 273 C110.4 272.6, 90.6 272.1, 62 271.9 M62 272 C56.1 271.9, 52 265.9, 51.5 258.1 M60.3 270.4 C54.9 273.3, 49.9 268.9, 48.6 258.8 M48.6 258.5 C50.1 253.2, 50.8 244.1, 50.8 235.8 M50.2 259.5 C50 252.3, 49.3 245.6, 49.9 233.2 M50 234 C51.1 223.8, 55.6 221.1, 60.6 221.9 M51.2 234.9 C51.4 224.1, 53.1 220.4, 62 221.5 M62 222 C62 222, 62 222, 62 222 M62 222 C62 222, 62 222, 62 222"/><text class="sk-t" x="95" y="253.8" font-size="20" text-anchor="middle">the</text><path class="sk-l2" d="M94.7 218.7 C95.9 205.5, 93.5 196.9, 95.9 163.5 M95.2 218.4 C95 196.1, 95.9 175.9, 95.9 164.9"/><path class="sk-l2" d="M94.4 163.9 C95.9 166.9, 97.9 168.8, 100.9 175.9 M95.2 163.9 C96.3 166.1, 97.9 168.6, 101.4 175.3"/><path class="sk-l2" d="M95.6 163.5 C93.9 166.5, 93.1 168.8, 88 175.3 M95.3 164.4 C93.7 167, 92.2 169.5, 88.1 175.2"/><path class="sk-f1" d="M237 66L363 66Q375 66 375 78L375 146Q375 158 363 158L237 158Q225 158 225 146L225 78Q225 66 237 66Z"/><path class="sk-l1" d="M237.3 67.7 C260.2 66.9, 286.6 68.3, 363.5 64.6 M236.1 66.2 C269.6 66.5, 301.6 65.6, 363 66 M363 66 C370.4 66.5, 376.1 69.1, 373 76.8 M363.8 65.4 C370.5 64, 377 69.8, 372.9 76.3 M376.5 78.4 C373 102, 372.8 128.5, 375.3 147.9 M374.8 79 C375.4 93.8, 375.4 109.6, 375.2 146.4 M375 146 C374.9 154.4, 372.2 160, 362.3 156.4 M375.6 144.9 C375.6 155.7, 369.3 159.4, 361.5 157.3 M364.2 157.5 C328.8 159, 293.7 157.3, 239.2 157.3 M363.3 158.9 C335.2 157.8, 308 158.2, 237.6 158.4 M237 158 C228.9 158.9, 226.9 154.1, 226.2 146.4 M235.5 156.6 C226.6 156.1, 223.6 154.1, 224.2 145.5 M223.9 144.8 C226.2 120.8, 223 97.6, 222.9 77.4 M225.9 145.9 C223.7 125.3, 224.9 102.2, 225.4 78.5 M225 78 C223.4 70.1, 230.3 67.9, 238.3 64.7 M223.6 76 C225.8 68.4, 231.5 64.9, 235.7 66.4 M237 66 C237 66, 237 66, 237 66 M237 66 C237 66, 237 66, 237 66"/><text class="sk-t sk-b" x="300" y="106" font-size="20" text-anchor="middle">note 2</text><text class="sk-t sk-cq" x="300" y="131.6" font-size="19.5" text-anchor="middle">the + cat</text><path class="sk-f2" d="M267 222L333 222Q345 222 345 234L345 260Q345 272 333 272L267 272Q255 272 255 260L255 234Q255 222 267 222Z"/><path class="sk-l2" d="M266.1 222.6 C280 220.5, 294.2 223.1, 334.9 223.2 M266.5 221.4 C285 223, 302.7 221.4, 333.5 221.8 M333 222 C343.1 222, 346.4 224.1, 343.4 234 M333 221.2 C341.9 221.7, 345.2 226.8, 343.3 231.6 M346.8 235 C345.6 239.9, 346.1 246.8, 343.7 261.9 M345.8 233 C344.3 243.9, 344.5 253.8, 346 259.4 M345 260 C346.9 266.7, 341.8 271.8, 332.4 272.3 M345.5 261.2 C342.9 266.3, 341.4 272.5, 333.7 270.6 M332.7 272.4 C313.4 271.3, 290.9 273.1, 269.1 271.8 M332.7 272.9 C316.1 272.5, 300.9 272, 266.6 272.6 M267 272 C259.4 271, 256.8 266.5, 255 259.9 M266.6 270.7 C257 274.4, 254.5 267.9, 255.7 262.2 M252.9 260 C254.3 252.7, 256.7 244.1, 253.3 233.9 M254.4 260.5 C254.8 253.2, 254.7 247.6, 254.9 233.2 M255 234 C253.8 226.6, 256.9 220.2, 265.6 222.6 M254 235.7 C255.7 228.3, 259.8 223.6, 269.2 220.2 M267 222 C267 222, 267 222, 267 222 M267 222 C267 222, 267 222, 267 222"/><text class="sk-t" x="300" y="253.8" font-size="20" text-anchor="middle">cat</text><path class="sk-l2" d="M297.8 217.4 C302.1 205.3, 298.4 198.3, 298.8 163.4 M299.9 218.8 C299.2 202.3, 300.4 186.2, 301 163.5"/><path class="sk-l2" d="M300.3 163.4 C301 166.8, 302.5 167.7, 306.7 175.9 M300.1 164 C302.4 167.6, 304.1 171, 306.4 174.9"/><path class="sk-l2" d="M299.9 164.6 C299 166.5, 297.7 167.8, 293.8 175.2 M300.2 163.7 C297.7 167.8, 295.5 172, 293.2 174.8"/><path class="sk-lbad sk-thick" d="M172.4 112.4 C181.6 112.1, 190.7 110.8, 218.4 110.5 M175.1 112.5 C190.1 112.2, 206.8 112.6, 220.1 112.9"/><path class="sk-lbad" d="M220.6 111.7 C217.9 113, 215.5 114.3, 208.7 119.1 M219.7 111.9 C216.1 114.5, 211.7 117, 209.1 118.9"/><path class="sk-lbad" d="M220.1 111.3 C218.5 109.9, 216.1 109, 209.2 105.1 M219.9 111.6 C217.9 110.4, 215.3 109.5, 209.2 105.4"/><text class="sk-t sk-cbad" x="197.5" y="96" font-size="18" text-anchor="middle">wait</text><path class="sk-f1" d="M442 66L568 66Q580 66 580 78L580 146Q580 158 568 158L442 158Q430 158 430 146L430 78Q430 66 442 66Z"/><path class="sk-l1" d="M441.1 67.4 C466.8 69, 491.1 66.9, 565.9 68 M442 66.3 C470.4 65.8, 500 66.5, 567.3 66.1 M568 66 C575 66.8, 578.9 70, 581.1 77.5 M566.5 68 C576.8 67.7, 578.2 67.9, 581.5 80.3 M579.6 78.7 C578.1 103, 579.2 132.1, 580.5 147.7 M579 78.2 C580.4 94.5, 581.8 112.6, 580.3 145.2 M580 146 C578.3 154.6, 578 159.9, 568.3 158.3 M579.5 145.6 C579.4 153.5, 576.5 157, 568.9 156.8 M570 160.1 C533.2 157.8, 498.6 157.9, 444.1 156.9 M567.8 158.8 C532.3 158.8, 493.8 158.7, 441.5 157.3 M442 158 C433.8 156.6, 431.7 154.2, 430.6 146.7 M440.9 157.2 C435 160, 431 152.5, 430.4 146.8 M429.7 145.5 C429.7 131.1, 431.7 113.6, 431 77 M430 146.5 C430.5 118.4, 428.8 92.5, 429.1 78.9 M430 78 C431.7 70.1, 434.6 64.8, 444.1 66.8 M432 79.1 C429.7 69.1, 433.1 65.9, 443.2 68.4 M442 66 C442 66, 442 66, 442 66 M442 66 C442 66, 442 66, 442 66"/><text class="sk-t sk-b" x="505" y="106" font-size="20" text-anchor="middle">note 3</text><text class="sk-t sk-cq" x="505" y="131.6" font-size="19.5" text-anchor="middle">the + cat + sat</text><path class="sk-f2" d="M472 222L538 222Q550 222 550 234L550 260Q550 272 538 272L472 272Q460 272 460 260L460 234Q460 222 472 222Z"/><path class="sk-l2" d="M469.8 222.3 C486.6 222.2, 498.7 221.4, 537.3 222.3 M472.4 221.5 C487.5 221.8, 504.6 221.9, 537.8 221.8 M538 222 C547.7 222.3, 549.2 225, 551.5 234.7 M540 223.8 C548.2 220.4, 551.5 225, 552 235.5 M549.9 235.3 C551 243.7, 548.4 251.5, 548.9 261.7 M550 234.4 C550.2 238.6, 549.7 244.6, 548.9 260.4 M550 260 C550.3 267, 547.6 271.6, 538.4 274.2 M549.4 261.9 C551.7 269.1, 543.6 270.1, 536.1 270.1 M538.5 270.5 C517.2 273.9, 498.8 273.2, 474.1 271.4 M537.2 272.8 C515.6 271.1, 495.9 270.1, 472.7 271.4 M472 272 C464.4 273.1, 461.6 266.5, 459.4 260.2 M472.1 271.3 C465.5 273.2, 462 266.3, 461.8 258.5 M458.7 260.7 C461.9 248.9, 460.7 240.8, 461.3 233.5 M460.7 258.9 C459 251.9, 460.5 244.7, 460.9 233.5 M460 234 C462.1 226.7, 465.6 221.5, 471.5 220.3 M458 234.4 C459.5 223.9, 466.4 219.5, 471.6 222.1 M472 222 C472 222, 472 222, 472 222 M472 222 C472 222, 472 222, 472 222"/><text class="sk-t" x="505" y="253.8" font-size="20" text-anchor="middle">sat</text><path class="sk-l2" d="M505.9 217.1 C503.3 206.7, 506.3 196.3, 505.6 162.5 M505.8 218.9 C505.8 204.4, 506 189.3, 505.3 163.5"/><path class="sk-l2" d="M504.9 163.3 C506.7 165.7, 507.4 168.5, 512.4 175.5 M504.6 164 C507.1 167.5, 509 170.3, 512 174.9"/><path class="sk-l2" d="M504.4 164.4 C502.9 167, 502.5 168.6, 497.9 174.9 M504.8 163.7 C502.7 167.7, 500.4 171.3, 497.9 174.8"/><path class="sk-lbad sk-thick" d="M380.6 112.1 C388.2 113.8, 399.6 113.4, 425.2 114 M378.8 112.7 C395.4 111.9, 409.9 111.6, 424.4 112.9"/><path class="sk-lbad" d="M425.1 111.6 C423.4 113.5, 420.3 115.1, 414.4 118.8 M425.1 112 C421.2 114.5, 416.7 116.5, 413.8 118.9"/><path class="sk-lbad" d="M424.7 111.2 C422.5 110.4, 420.9 109.8, 413.3 104.7 M425.2 111.7 C420.8 109.4, 416.7 107.2, 414 105.4"/><text class="sk-t sk-cbad" x="402.5" y="96" font-size="18" text-anchor="middle">wait</text><text class="sk-t" x="300" y="314" font-size="20" text-anchor="middle">Note 3 cannot start before note 2 is done.</text></svg><figcaption>In short: an RNN keeps one note and rewrites it at each word. The red arrows are the waits, and they are the reason it is slow.</figcaption></figure>

**The equation of an RNN.** The function $$f$$ in its most basic form is one matrix for the new token, one matrix for the old state, and a squashing function:

$$
h_t = \tanh(W x_t + U h_{t-1} + b)
$$

$$W$$ and $$U$$ are matrices of learned weights, and $$b$$ is a learned vector. $$\tanh$$ squashes each number into the range from $$-1$$ to $$1$$, so the state cannot grow without limit. The same $$W$$, $$U$$ and $$b$$ are used at every step. This is why one RNN can read a sentence of any length.

Here is one real calculation with a hidden state of 2 numbers. We start from $$h_0 = [0, 0]$$, and the word "the" has the vector $$x_1 = [1, 0]$$. With our small weights, $$W x_1 = [0.5, 0.8]$$, $$U h_0 = [0, 0]$$ and $$b = [0, 0.1]$$. The sum is $$[0.5, 0.9]$$, and $$\tanh$$ gives $$h_1 = [0.462, 0.716]$$. For the next word, "cat", the sum is $$[0.116, 0.633]$$, so $$h_2 = [0.115, 0.560]$$. Part of $$h_2$$ comes from "cat", and part comes from $$h_1$$, so it still carries a trace of "the".

### The RNN cell in code

The equation is one line of Python. Here it is as a function, our **Method 1**. It takes the word vector `x`, the old state `h` and the three learned pieces, and it returns the new state:

```python
def rnn_cell(x, h, W, U, b):
    """Method 1: one step of a basic RNN, h_t = tanh(W x_t + U h_(t-1) + b)."""
    return torch.tanh(W @ x + U @ h + b)
```

The sign `@` is a matrix product in Python. `W @ x` is $$W x_t$$, and `U @ h` is $$U h_{t-1}$$. Now we give the same numbers to PyTorch's own cell, `nn.RNNCell`, our **Method 2**, and we run both on "the cat sat":

```python
W = torch.tensor([[0.5, -0.3], [0.8, 0.2]])        # input weights   (hidden 2, input 2)
U = torch.tensor([[0.9, 0.0], [0.1, 0.4]])         # state weights   (hidden 2, hidden 2)
b = torch.tensor([0.0, 0.1])                       # bias            (hidden 2,)
words = {'the': [1.0, 0.0], 'cat': [0.0, 1.0], 'sat': [1.0, 1.0]}

lib = nn.RNNCell(2, 2, nonlinearity='tanh')        # Method 2: PyTorch's cell, given the same numbers
with torch.no_grad():
    lib.weight_ih.copy_(W)
    lib.weight_hh.copy_(U)
    lib.bias_ih.copy_(b)
    lib.bias_hh.zero_()                            # PyTorch has two biases; their sum plays the role of b
```

```python
h_ours = torch.zeros(2)                            # h_0 = [0, 0]
h_lib = torch.zeros(1, 2)                          # the library wants a batch dimension: (1, 2)
with torch.no_grad():
    for w, x in words.items():
        x = torch.tensor(x)
        h_ours = rnn_cell(x, h_ours, W, U, b)                 # step t needs h from step t - 1
        h_lib = lib(x.unsqueeze(0), h_lib)
        log(f'  {w!r:6} ours h = {r3(h_ours)}   nn.RNNCell h = {r3(h_lib[0])}')
```

```text
== 1. RNN cell: our function against nn.RNNCell (same W, U, b)
  'the'  ours h = [0.462, 0.716]   nn.RNNCell h = [0.462, 0.716]
  'cat'  ours h = [0.115, 0.56]   nn.RNNCell h = [0.115, 0.56]
  'sat'  ours h = [0.295, 0.871]   nn.RNNCell h = [0.295, 0.871]
  max |ours - library| over the 3 steps: 0.0e+00
```

The first two rows are the numbers that we computed by hand above. The library gives the same three states, with a difference of exactly 0. So `nn.RNNCell` is our one-line function and nothing more.

Three details in this code confuse many learners. First, PyTorch keeps two bias vectors, `bias_ih` and `bias_hh`, and adds both. They act as one $$b$$, so we put our $$b$$ in one of them and zeros in the other. Second, the library always expects a **batch**, a stack of several sentences, so its state has the shape (1, 2), not (2,).

Third, look at the loop. The same `W`, `U` and `b` go into every step. The network does not get new weights for word 3. It only gets a new state.

> [!DEFINITION] Shape of a tensor
> The size of each axis of an array of numbers, written in brackets. A vector of 2 numbers has the shape (2,). A batch of one such vector has the shape (1, 2). A sentence of 12 tokens, each a vector of 512 numbers, has the shape (12, 512).

## Why a plain RNN forgets

An RNN learns by **backpropagation**. The error at the end of the sentence flows back through every step, and each step tells its weights how to change. To go back one step, the error is multiplied by the derivative of that step. To go back 50 steps, it is multiplied 50 times.

If each multiplication makes the signal smaller, say by a factor of 0.5, then after 50 steps the signal is $$0.5^{50} \approx 8.9 \times 10^{-16}$$. That is zero for all practical purposes. The first words of a long sentence then get no learning signal from the last words. This is the **vanishing gradient** problem.

> [!DEFINITION] Gradient
> A number for each weight that says how the error changes when that weight changes a little. Training moves each weight a small distance against its gradient. If the gradient of a step is almost zero, that step learns almost nothing.

We measured this. The run below makes an untrained RNN with a hidden state of 64 numbers. It measures how much a change at step 0 still changes the state at step $$T$$. Each point is the average of 20 random networks.

<figure class="fig"><svg viewBox="0 0 780 320" role="img" aria-label="Size of the gradient that reaches step 0 from step T, on a log scale. In an untrained tanh RNN it falls from about 4 to 2 times 10 to the minus 16 after 50 steps. In a default LSTM it falls to about 5 times 10 to the minus 11. In an LSTM whose forget gates start open, it stays near 2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="550" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">1e-16</text><line class="grid" x1="64" y1="216.7" x2="550" y2="216.7"/><text class="t-tick" x="56.0" y="220.7" text-anchor="end">1e-12</text><line class="grid" x1="64" y1="163.3" x2="550" y2="163.3"/><text class="t-tick" x="56.0" y="167.3" text-anchor="end">1e-8</text><line class="grid" x1="64" y1="110.0" x2="550" y2="110.0"/><text class="t-tick" x="56.0" y="114.0" text-anchor="end">1e-4</text><line class="grid" x1="64" y1="56.7" x2="550" y2="56.7"/><text class="t-tick" x="56.0" y="60.7" text-anchor="end">1</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">1</text><text class="t-tick" x="73.9" y="290.0" text-anchor="middle">2</text><text class="t-tick" x="103.7" y="290.0" text-anchor="middle">5</text><text class="t-tick" x="153.3" y="290.0" text-anchor="middle">10</text><text class="t-tick" x="252.4" y="290.0" text-anchor="middle">20</text><text class="t-tick" x="351.6" y="290.0" text-anchor="middle">30</text><text class="t-tick" x="550.0" y="290.0" text-anchor="middle">50</text><line class="axis" x1="64" y1="270" x2="550" y2="270"/><polyline class="l1" points="64.0,48.8 73.9,53.6 103.7,67.4 153.3,90.1 252.4,133.3 351.6,178.1 550.0,266.0"/><g class="mark"><title>tanh RNN, 1: 1e1</title><circle class="s1 ring" cx="64.0" cy="48.8" r="5"/></g><g class="mark"><title>tanh RNN, 2: 1e0</title><circle class="s1 ring" cx="73.9" cy="53.6" r="5"/></g><g class="mark"><title>tanh RNN, 5: 1e-1</title><circle class="s1 ring" cx="103.7" cy="67.4" r="5"/></g><g class="mark"><title>tanh RNN, 10: 1e-3</title><circle class="s1 ring" cx="153.3" cy="90.1" r="5"/></g><g class="mark"><title>tanh RNN, 20: 1e-6</title><circle class="s1 ring" cx="252.4" cy="133.3" r="5"/></g><g class="mark"><title>tanh RNN, 30: 1e-9</title><circle class="s1 ring" cx="351.6" cy="178.1" r="5"/></g><g class="mark"><title>tanh RNN, 50: 1e-16</title><circle class="s1 ring" cx="550.0" cy="266.0" r="5"/></g><polyline class="l2" points="64.0,52.6 73.9,56.1 103.7,65.8 153.3,80.8 252.4,110.3 351.6,138.0 550.0,194.5"/><g class="mark"><title>LSTM, default start, 1: 1e0</title><circle class="s2 ring" cx="64.0" cy="52.6" r="5"/></g><g class="mark"><title>LSTM, default start, 2: 1e0</title><circle class="s2 ring" cx="73.9" cy="56.1" r="5"/></g><g class="mark"><title>LSTM, default start, 5: 1e-1</title><circle class="s2 ring" cx="103.7" cy="65.8" r="5"/></g><g class="mark"><title>LSTM, default start, 10: 1e-2</title><circle class="s2 ring" cx="153.3" cy="80.8" r="5"/></g><g class="mark"><title>LSTM, default start, 20: 1e-4</title><circle class="s2 ring" cx="252.4" cy="110.3" r="5"/></g><g class="mark"><title>LSTM, default start, 30: 1e-6</title><circle class="s2 ring" cx="351.6" cy="138.0" r="5"/></g><g class="mark"><title>LSTM, default start, 50: 1e-10</title><circle class="s2 ring" cx="550.0" cy="194.5" r="5"/></g><polyline class="l3" points="64.0,49.1 73.9,49.5 103.7,50.5 153.3,51.2 252.4,51.5 351.6,52.1 550.0,52.2"/><g class="mark"><title>LSTM, forget gate open, 1: 1e1</title><circle class="s3 ring" cx="64.0" cy="49.1" r="5"/></g><g class="mark"><title>LSTM, forget gate open, 2: 1e1</title><circle class="s3 ring" cx="73.9" cy="49.5" r="5"/></g><g class="mark"><title>LSTM, forget gate open, 5: 1e0</title><circle class="s3 ring" cx="103.7" cy="50.5" r="5"/></g><g class="mark"><title>LSTM, forget gate open, 10: 1e0</title><circle class="s3 ring" cx="153.3" cy="51.2" r="5"/></g><g class="mark"><title>LSTM, forget gate open, 20: 1e0</title><circle class="s3 ring" cx="252.4" cy="51.5" r="5"/></g><g class="mark"><title>LSTM, forget gate open, 30: 1e0</title><circle class="s3 ring" cx="351.6" cy="52.1" r="5"/></g><g class="mark"><title>LSTM, forget gate open, 50: 1e0</title><circle class="s3 ring" cx="550.0" cy="52.2" r="5"/></g><line class="grid" x1="556.0" y1="52.2" x2="566.0" y2="52.2"/><rect class="s3" x="570.0" y="47.2" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="56.2" text-anchor="start">LSTM, forget gate open: 1e0</text><line class="grid" x1="556.0" y1="194.5" x2="566.0" y2="194.5"/><rect class="s2" x="570.0" y="189.5" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="198.5" text-anchor="start">LSTM, default start: 1e-10</text><line class="grid" x1="556.0" y1="266.0" x2="566.0" y2="266.0"/><rect class="s1" x="570.0" y="261.0" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="270.0" text-anchor="start">tanh RNN: 1e-16</text><text class="t-tick" x="307.0" y="310.0" text-anchor="middle">distance T in steps</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">size of the gradient (log scale)</text></svg><figcaption>The size of the gradient from step T back to step 0, on a log scale. In a tanh RNN it falls from about 4 to 2 × 10⁻¹⁶ after 50 steps. An LSTM with its default start falls too, to about 5 × 10⁻¹¹. An LSTM whose forget gates start open keeps a signal of about 2 for all 50 steps.</figcaption></figure>

### The vanishing gradient in code

Where does the factor of 0.5 per step come from? Take the derivative of one step, $$h_t = \tanh(W x_t + U h_{t-1} + b)$$, with respect to the old state. The chain rule gives two factors: the derivative of $$\tanh$$, which is $$1 - \tanh^2$$, and the matrix $$U$$.

$$
\frac{\partial h_t}{\partial h_{t-1}} = \operatorname{diag}\!\left(1 - h_t^2\right) U,
\qquad
\frac{\partial h_T}{\partial h_0} = \frac{\partial h_T}{\partial h_{T-1}} \cdots \frac{\partial h_2}{\partial h_1}\,\frac{\partial h_1}{\partial h_0}
$$

Read the left formula first. $$\operatorname{diag}(1 - h_t^2)$$ is a matrix with the numbers $$1 - h_t^2$$ on its diagonal and zeros elsewhere. Each of these numbers is between 0 and 1, because $$\tanh$$ is flat when its input is large. The right formula says that the path from step 0 to step $$T$$ is a product of $$T$$ such matrices, one for each step. A product of many matrices that each shrink a vector gets very small.

Our **Method 1** builds this product by hand, one factor at each step of the loop. **Method 2** lets PyTorch's `autograd` do the same chain rule for us. If our formula is right, the two give the same numbers:

```python
# Method 1: run the loop and keep each state; then build d h_T / d h_0 as a product of T small matrices
h = torch.zeros(d, dtype=torch.float64)
J = torch.eye(d, dtype=torch.float64)              # d h_0 / d h_0 = identity
norms_hand = {}
for t in range(T):
    h = torch.tanh(Wd @ x_seq[t] + Ud @ h + bd)
    step = torch.diag(1 - h ** 2) @ Ud             # d h_t / d h_(t-1) = diag(1 - h_t^2) U   (tanh' = 1 - tanh^2)
    J = step @ J                                   # chain rule: one more factor for each step
    norms_hand[t + 1] = (torch.ones(d, dtype=torch.float64) @ J).norm().item()   # gradient of sum(h_T)

# Method 2: autograd does the same chain rule for us
norms_auto = {}
for Tm in [1, 5, 10, 20, 50]:
    h0 = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    h = h0
    for t in range(Tm):
        h = torch.tanh(Wd @ x_seq[t] + Ud @ h + bd)
    g, = torch.autograd.grad(h.sum(), h0)
    norms_auto[Tm] = g.norm().item()
```

`J` holds the product so far, a 64 × 64 matrix. At each step, we compute the new factor `step` and multiply it in from the left. To turn the matrix into one number, we ask how much the sum of the 64 entries of $$h_T$$ changes. That is the row of ones times `J`. Then we take the length of that row.

```text
== 3. Vanishing gradient: multiply the step derivatives by hand, compare with autograd
   tanh RNN, hidden 64, PyTorch default start, one random network, 64-bit numbers
  T =  1: |d sum(h_T) / d h_0| by hand 2.987e+00   autograd 2.987e+00
  T =  5: |d sum(h_T) / d h_0| by hand 1.218e-01   autograd 1.218e-01
  T = 10: |d sum(h_T) / d h_0| by hand 1.367e-03   autograd 1.367e-03
  T = 20: |d sum(h_T) / d h_0| by hand 5.657e-07   autograd 5.657e-07
  T = 50: |d sum(h_T) / d h_0| by hand 9.586e-18   autograd 9.586e-18
  average shrink per step: x 0.440; |U| largest stretch (top singular value) 1.141
```

The two columns agree to all four digits. So the vanishing gradient is not a mystery inside the library. It is our product of 50 small matrices. On average, each step multiplies the signal by 0.440. Over the 49 steps from $$T = 1$$ to $$T = 50$$, that gives $$0.44^{49} \approx 3 \times 10^{-18}$$, the ratio of the last row to the first.

The last number is the trap that many learners fall into. The matrix $$U$$ alone can stretch a vector by up to 1.141, so you might expect the signal to grow. But each step also multiplies by $$1 - h_t^2$$, which is less than 1, and the stretch and the squash rarely line up. The chart above is the average of 20 networks; this run is one network, so its numbers differ a little.

## LSTM: a memory with gates

The **long short-term memory** (LSTM, Hochreiter and Schmidhuber, 1997) adds a second vector, the **cell** $$c_t$$, next to the hidden state. The cell is a memory line that runs along the whole sentence. At each step, small learned switches called **gates** decide what to keep and what to add:

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)
$$

Read it from the left. $$f_t$$ is the **forget gate**: a number from 0 to 1 for each entry of the cell. A value of 1 keeps the old memory, and 0 erases it.

$$i_t$$ is the **input gate**: how much of the new content $$\tilde{c}_t$$ to write. $$o_t$$ is the **output gate**: how much of the cell to show in the hidden state. The symbol $$\odot$$ means "multiply entry by entry". Each gate is a sigmoid of $$W x_t + U h_{t-1} + b$$, with its own weights.

The key is the first term. Along the cell line, the signal is multiplied only by $$f_t$$, with no squashing function. If the forget gate learns to stay near 1, the signal survives. Compare the numbers: $$0.5^{50} \approx 10^{-15}$$, but $$0.95^{50} = 0.077$$. A forget gate of 0.95 keeps about 8% of the signal after 50 steps.

Our chart shows both sides. With the default start, the forget gate is near 0.5, and the LSTM forgets almost as fast as the RNN. When we add 3 to the forget bias, the gate starts near 0.95, and the signal stays near 2 for all 50 steps. Training can learn this open gate. So an LSTM *can* remember long, but it does not do it for free.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="An LSTM has a memory line. A forget gate erases, an input gate writes, and an output gate shows a part of the memory."><text class="sk-t sk-b" x="64" y="48" font-size="20" text-anchor="middle">old</text><text class="sk-t sk-b" x="64" y="72" font-size="20" text-anchor="middle">memory</text><text class="sk-t sk-b" x="540" y="48" font-size="20" text-anchor="middle">new</text><text class="sk-t sk-b" x="540" y="72" font-size="20" text-anchor="middle">memory</text><path class="sk-l1 sk-thick" d="M19.1 103.4 C131.2 105.8, 240.9 105.6, 571.3 103.4 M19.8 103.9 C212.5 106.7, 406.1 106.7, 572 103.7"/><path class="sk-l1 sk-thick" d="M20.4 120.8 C130.2 117.9, 241.5 118.3, 571.8 120.5 M19.9 119.6 C224.9 118.5, 429.2 119.1, 572.2 119.6"/><path class="sk-l1" d="M583.9 112.3 C582.2 112.7, 579.2 114.8, 573.2 118.5 M584.1 112.1 C579.6 114.4, 575.6 117.3, 573.2 119"/><path class="sk-l1" d="M583.4 111.9 C581.3 111.2, 579.7 109.5, 572.1 106 M584.2 111.9 C581.4 110.2, 579.2 108.9, 572.5 105.5"/><circle class="sk-fbad" cx="110" cy="112" r="23"/><path class="sk-lbad" d="M102.9 90.2 C106.7 88, 112.2 87.8, 116.3 89.2 C120.5 90.7, 125 94.2, 127.7 98.7 C130.4 103.2, 132.7 110.9, 132.3 116.3 C132 121.7, 129 127.4, 125.6 130.8 C122.1 134.3, 116.5 137.2, 111.8 137.1 C107.1 137.1, 101.2 133.8, 97.4 130.6 C93.6 127.4, 90 122.9, 89 118 C88.1 113.1, 88.6 106.2, 91.8 101.3 C95 96.3, 104.6 90.4, 108.3 88.4 C112 86.5, 114 89.1, 113.9 89.6 M104.9 87.5 C109.2 85.9, 114.9 86.8, 119.3 89.6 C123.7 92.4, 129.5 99.1, 131.4 104.2 C133.2 109.3, 132 115.6, 130.4 120.3 C128.9 125, 125.8 129.6, 122 132.4 C118.2 135.3, 112.3 138.1, 107.8 137.3 C103.3 136.4, 98.1 131.7, 95.1 127.5 C92 123.3, 89.7 116.8, 89.6 111.9 C89.6 107, 92 102, 94.6 98.1 C97.3 94.2, 103.9 90, 105.7 88.5 C107.6 87.1, 105.6 89.2, 105.5 89.4"/><text class="sk-t sk-b" x="110" y="120.84" font-size="26" text-anchor="middle">×</text><circle class="sk-f3" cx="300" cy="112" r="23"/><path class="sk-l3" d="M308.7 92.9 C313 94.4, 317.9 97.8, 319.9 102 C321.9 106.1, 321.7 113.3, 320.5 117.8 C319.4 122.3, 316.5 126.2, 312.8 128.9 C309.1 131.6, 303 134.2, 298.4 134 C293.9 133.8, 288.9 130.9, 285.6 127.5 C282.2 124.2, 278.8 118.9, 278.3 114.1 C277.7 109.2, 279.6 102.5, 282.2 98.6 C284.7 94.7, 288.7 91.4, 293.7 90.7 C298.6 90, 308.7 93.3, 312.1 94.3 C315.4 95.2, 313.9 96.3, 313.6 96.4 M293.6 91.5 C297.9 89.7, 304 88.7, 308.1 90.5 C312.3 92.2, 316.3 98, 318.5 102 C320.8 106, 322.5 110.2, 321.8 114.4 C321 118.6, 317.3 124, 314 127.2 C310.6 130.5, 306.1 133.9, 301.7 134 C297.3 134.1, 291.6 130.9, 287.7 127.7 C283.7 124.5, 279.3 118.8, 278.2 114.7 C277 110.5, 278.3 106.7, 280.8 102.8 C283.3 99, 291.2 93.4, 293.3 91.7 C295.4 89.9, 293.4 91.8, 293.4 92.2"/><text class="sk-t sk-b" x="300" y="120.84" font-size="26" text-anchor="middle">+</text><circle class="sk-f4" cx="470" cy="112" r="11"/><path class="sk-l4" d="M471.9 102.4 C474.2 102.8, 477.3 104.2, 478.7 105.6 C480.1 107, 480.3 108.6, 480.1 110.6 C480 112.7, 479.2 116.2, 477.7 118.1 C476.3 119.9, 473.5 121.6, 471.5 122 C469.5 122.4, 467.7 121.2, 465.7 120.3 C463.7 119.4, 460.4 118.4, 459.4 116.4 C458.5 114.3, 459 109.9, 459.9 107.9 C460.8 105.8, 462.4 105, 464.5 104.1 C466.7 103.2, 471.4 102.8, 472.9 102.6 C474.3 102.3, 473.3 102.6, 473.2 102.6 M464.9 103.4 C466.5 102.2, 469.6 100.5, 471.5 101 C473.5 101.5, 474.9 104.6, 476.5 106.5 C478.1 108.5, 481.1 110.3, 481.1 112.5 C481.2 114.7, 478.6 118.2, 476.8 119.7 C475 121.1, 472 120.9, 470.3 121.4 C468.5 121.8, 467.8 123.3, 466.3 122.5 C464.8 121.8, 462.1 119.4, 461.3 116.8 C460.5 114.2, 461.1 109.2, 461.4 106.9 C461.8 104.6, 463.1 103.5, 463.5 102.8 C463.9 102.1, 463.3 102.9, 463.8 102.9"/><path class="sk-fbad" d="M32 208L188 208Q200 208 200 220L200 292Q200 304 188 304L32 304Q20 304 20 292L20 220Q20 208 32 208Z"/><path class="sk-lbad" d="M29.8 207.4 C64.9 206.4, 92.4 210.3, 186.8 207.4 M31.9 208.8 C77.7 210.4, 125.5 210.4, 189 207.5 M188 208 C196.4 207.5, 201.7 213.5, 198.8 221.2 M187.1 207 C198.3 209.5, 198.5 213.8, 198.8 221.9 M202.1 221.6 C198.5 237.1, 199.7 249.4, 201.4 293.9 M199.6 219.1 C199.4 244.1, 199.7 268.1, 199.6 292.7 M200 292 C199.5 301.5, 196.3 306, 187.5 306.2 M200.3 291.1 C200.3 299.9, 193.5 303.6, 185.9 301.9 M186.1 305.2 C136.3 303.7, 84.1 304.6, 34.1 304.3 M187.1 304.9 C143.4 305.9, 99.6 304.5, 32.9 304.7 M32 304 C25 305.5, 21.8 301.2, 18.9 291.4 M32.8 302.8 C22.5 305.6, 20.5 299.7, 22.1 291.8 M21.3 293.2 C22.9 271.7, 22.1 255.6, 18.7 220.4 M20.1 290.9 C20.1 267.1, 18.9 242.5, 19.5 220.1 M20 220 C19.2 213.2, 22.9 207, 32.4 206.1 M19.4 221 C20.5 213.1, 23.1 207.2, 32.6 208.9 M32 208 C32 208, 32 208, 32 208 M32 208 C32 208, 32 208, 32 208"/><text class="sk-t sk-b" x="110" y="237.2" font-size="20" text-anchor="middle">forget gate</text><text class="sk-t sk-cq" x="110" y="262.8" font-size="19.5" text-anchor="middle">keep it or</text><text class="sk-t sk-cq" x="110" y="288.4" font-size="19.5" text-anchor="middle">erase it?</text><path class="sk-f3" d="M222 208L378 208Q390 208 390 220L390 292Q390 304 378 304L222 304Q210 304 210 292L210 220Q210 208 222 208Z"/><path class="sk-l3" d="M222.9 206.3 C252.3 211.6, 284 207.8, 378.1 210.1 M222.3 208 C272.6 207.2, 321.2 206.6, 377.2 207.2 M378 208 C384.7 207, 391.9 212.5, 389.2 218 M376.3 206.7 C384.7 206.1, 391.8 209.8, 389.2 221.1 M388 222.2 C390.9 245.2, 388.4 268.5, 389.8 293.8 M390.6 219.3 C390.9 240.6, 391.5 261, 390.5 291.7 M390 292 C391.5 299.9, 385.9 303.7, 377.7 303.7 M390.2 293.4 C387.6 301.5, 385.7 302.6, 378.1 306.2 M379 306.1 C321.9 301, 267.4 301.1, 224.1 304.8 M378.7 304.9 C328.2 304.6, 278.3 304.6, 221.9 304.8 M222 304 C215.5 303.5, 211.8 299.6, 212.1 290.9 M224 302.9 C212.9 304.8, 211.4 299.5, 208.4 294.5 M210.3 290 C210.6 277, 211 258.6, 209.1 220.9 M210.8 291.5 C210.9 273.9, 210.7 255.3, 209.1 220.9 M210 220 C209.6 213.7, 213.9 207.7, 224.1 208 M209.8 220.3 C210.4 212, 216.5 209.8, 221 206.7 M222 208 C222 208, 222 208, 222 208 M222 208 C222 208, 222 208, 222 208"/><text class="sk-t sk-b" x="300" y="237.2" font-size="20" text-anchor="middle">input gate</text><text class="sk-t sk-cq" x="300" y="262.8" font-size="19.5" text-anchor="middle">write the</text><text class="sk-t sk-cq" x="300" y="288.4" font-size="19.5" text-anchor="middle">new word?</text><path class="sk-f4" d="M412 208L568 208Q580 208 580 220L580 292Q580 304 568 304L412 304Q400 304 400 292L400 220Q400 208 412 208Z"/><path class="sk-l4" d="M411.7 209.6 C444.2 208.2, 475.6 205.6, 569.4 208.3 M412.7 207.2 C465.3 208.2, 519 209.2, 567.7 206.9 M568 208 C577.4 206.4, 577.8 211.5, 579.6 219.1 M569.9 206.5 C576.1 207.9, 580.1 210.9, 579.7 220.3 M578.3 218.3 C579 238.8, 581.6 258.7, 578.2 293.8 M579.4 219.5 C578.3 237.1, 579.1 253.9, 579.1 292.9 M580 292 C579.1 298.3, 575.4 305.9, 567.8 305.5 M580.1 291.3 C580 298.1, 577.9 301.7, 570.3 305.5 M567.4 302.6 C507.4 306.8, 450.8 306, 414.1 305.3 M568.1 304.9 C513 305.6, 456.9 304.7, 410.9 305 M412 304 C406.1 306, 401.8 297.9, 400.9 290.4 M410.7 302.9 C403.3 304.1, 402.3 299.3, 399.8 292.2 M399.3 291.2 C398.3 263.6, 399.8 237.1, 399.4 221.4 M399.3 292.2 C399.4 266.4, 400.2 239.4, 400.9 219.6 M400 220 C400 209.9, 404.9 208.4, 411.5 209.9 M400.3 219.6 C400.2 210.8, 404.8 207.4, 414.5 209.4 M412 208 C412 208, 412 208, 412 208 M412 208 C412 208, 412 208, 412 208"/><text class="sk-t sk-b" x="490" y="237.2" font-size="20" text-anchor="middle">output gate</text><text class="sk-t sk-cq" x="490" y="262.8" font-size="19.5" text-anchor="middle">show how much</text><text class="sk-t sk-cq" x="490" y="288.4" font-size="19.5" text-anchor="middle">of it now?</text><path class="sk-lbad" d="M108.4 204.4 C108.5 190.9, 108.4 176.8, 108.4 138.5 M111.1 204.5 C109.3 180.6, 109.3 157.7, 110.1 140.9"/><path class="sk-lbad" d="M110.6 139.7 C111.4 141.8, 112.7 144, 116.6 151.6 M109.7 139.9 C113 144.1, 115.4 148.3, 116.9 151.4"/><path class="sk-lbad" d="M110.1 139.3 C109.4 141.5, 107.9 144.1, 103.7 150.9 M109.9 139.6 C108.7 142.1, 107.1 144.8, 103.7 151.3"/><path class="sk-l3" d="M299.1 205.4 C299.2 192.6, 298.3 177.7, 297.9 142 M300 204.3 C299.4 188.7, 300.4 174.8, 299.3 140.1"/><path class="sk-l3" d="M299.2 140.1 C301.9 142.4, 302.8 144.3, 306.4 151.2 M300.1 139.8 C301.3 142.5, 303.2 145.2, 306.6 151.1"/><path class="sk-l3" d="M300.3 139.7 C298.3 142, 298 144.4, 293.5 150.6 M300.3 140.3 C298.5 143.4, 296.7 146.2, 293.4 151"/><path class="sk-l4" d="M469.7 124 C474 140.1, 474.8 157.3, 483.9 205.1 M469 126.1 C474.4 149.5, 477.7 171, 482.7 203.2"/><path class="sk-l4" d="M481.4 204.4 C479.7 202.7, 479 200.2, 473.3 193.8 M481.8 203.7 C479.3 201, 476.5 198.1, 473.3 193.6"/><path class="sk-l4" d="M482.6 204 C483.1 202, 484.8 199.5, 487 192.7 M481.9 204.2 C484 200.1, 485.3 196, 486.7 192.3"/><path class="sk-l4" d="M490.3 307 C491.6 315.1, 489.1 322.7, 491.5 342.2 M490.1 307.9 C490 320.2, 488.8 331.4, 489.9 342.6"/><path class="sk-l4" d="M489.7 341.2 C488.4 339.5, 487.7 338, 482.7 330.3 M490.2 341.7 C487.4 337.8, 485.1 333.8, 483.4 331"/><path class="sk-l4" d="M489.2 342.4 C491.8 339.2, 492 338.1, 496.6 331.2 M490.3 342.2 C492.3 337.5, 495.1 333.1, 497 330.9"/><text class="sk-t sk-b" x="490" y="368" font-size="20" text-anchor="middle">hidden state</text><text class="sk-t" x="200" y="356" font-size="20" text-anchor="middle">Each gate is a number</text><text class="sk-t" x="200" y="381" font-size="20" text-anchor="middle">from 0 to 1.</text></svg><figcaption>In short: the memory line runs straight through the cell. Three gates decide what to erase, what to add and what to show.</figcaption></figure>

### The LSTM cell in code

An LSTM step has more lines than an RNN step, but each line is one piece of the equation above. PyTorch stores the weights of the four gates in one stacked matrix, so one matrix product computes all four at once. Then we cut the result into four parts:

```python
def lstm_cell(x, h, c, W, U, b):
    """Method 1: one LSTM step. W, U, b hold the four gates stacked in PyTorch's order: i, f, g, o."""
    z = x @ W.T + h @ U.T + b                      # (batch, 4 * hidden): all four gates in one product
    i, f, g, o = z.chunk(4, dim=-1)                # split into four (batch, hidden) pieces
    i = torch.sigmoid(i)                           # input gate: how much new content to write (0..1)
    f = torch.sigmoid(f)                           # forget gate: how much old memory to keep (0..1)
    g = torch.tanh(g)                              # the new content c~ (-1..1)
    o = torch.sigmoid(o)                           # output gate: how much of the cell to show (0..1)
    c = f * c + i * g                              # the cell line: c_t = f * c_(t-1) + i * c~
    h = o * torch.tanh(c)                          # the hidden state: h_t = o * tanh(c_t)
    return h, c, f
```

Match the last two lines with the equation. `f * c` is $$f_t \odot c_{t-1}$$, and `i * g` is $$i_t \odot \tilde{c}_t$$. In PyTorch, `*` multiplies entry by entry, which is exactly $$\odot$$. The variable `g` is the new content $$\tilde{c}_t$$; PyTorch calls it "g". The function also returns `f`, so that we can look at the forget gate.

Why `x @ W.T` and not `W @ x`? Here `x` has a batch axis in front, with the shape (batch, input). A row of numbers times the transposed matrix gives the same result as the matrix times a column. You will see this `.T` in almost all PyTorch code, and it is the first thing to check when a shape error appears.

Now Method 2. We make an `nn.LSTMCell` with 4 inputs and 3 hidden numbers, take its random weights, and run both versions for 5 steps:

```python
d_in, d_h = 4, 3
cell = nn.LSTMCell(d_in, d_h)                      # Method 2, with its own random weights
Wl, Ul = cell.weight_ih.detach(), cell.weight_hh.detach()          # (12, 4) and (12, 3): 4 gates x 3 numbers
bl = (cell.bias_ih + cell.bias_hh).detach()                         # (12,)
xs = torch.randn(5, 1, d_in)                                        # 5 steps, batch 1
h1, c1 = torch.zeros(1, d_h), torch.zeros(1, d_h)
h2, c2 = torch.zeros(1, d_h), torch.zeros(1, d_h)
with torch.no_grad():
    for t in range(5):
        h1, c1, _ = lstm_cell(xs[t], h1, c1, Wl, Ul, bl)
        h2, c2 = cell(xs[t], (h2, c2))
```

```text
== 2. LSTM cell: our function against nn.LSTMCell (input 4, hidden 3, 5 steps)
  weight_ih (12, 4)  weight_hh (12, 3)  bias (12,)  (4 gates x 3)
  ours    h_5 = [-0.076, -0.146, -0.486]  c_5 = [-0.235, -0.836, -0.774]
  library h_5 = [-0.076, -0.146, -0.486]  c_5 = [-0.235, -0.836, -0.774]
  max |ours - library|: h 0.0e+00, c 0.0e+00
  forget gate of an untrained LSTM (hidden 64): mean 0.541; with +3 on its bias: mean 0.949
```

The weight matrix has 12 rows: 4 gates times 3 hidden numbers. After 5 steps, our state and the library's state are equal to the last digit. The order of the four blocks is the most common mistake here. PyTorch uses input, forget, content, output. If you cut the blocks in another order, the code runs without an error, but the numbers are wrong.

The last line connects the code with the chart. In an untrained LSTM, the forget gate is about 0.541, so the cell loses about half of its memory at each step. We add 3 to the second quarter of the bias, which is the forget block, and the gate opens to 0.949. That is the "LSTM, forget gate open" curve of the chart.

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
> Note the phrase "a fixed dimensionality". It is the strength of the design, and it is also its weak point, as the next papers show.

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
> Take "le chat noir". Suppose the model gives "le" a probability of 0.9, then "chat" 0.7, then "noir" 0.6. The probability of the sentence is $$0.9 \times 0.7 \times 0.6 = 0.378$$. Training makes $$-\log$$ of this number small. Here $$-\log 0.378 = 0.97$$, which is the sum of $$-\log$$ of the three steps.
>
> This is the same next-token loss that GPT models use today, and it is the loss of the Transformer's decoder too. What changes between the models is *how* each step computes its probability, not this equation.

### Sequence to sequence in code

To see the whole machine work, we need a task that a laptop can learn in half a minute. Ours is to reverse a list of digits: "3 1 4" goes in, and "4 1 3" must come out. It looks easy, but it has the hard part of translation. The decoder must write the first output before it has seen anything except the encoder's summary, and the first output is the *last* input.

The vocabulary has 12 tokens: the digits 0 to 9, a start token (10) and an end token (11). We trained a small model with the library's `nn.LSTM` for 2,500 steps. Then we wrote the two loops of Sutskever et al. by hand, with our `lstm_cell` from above and the trained weights:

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

Read it as two loops. The first loop is the encoder. It reads one digit per step, and it throws away every state except the last pair `h, c`. That pair is the fixed-length vector $$c$$ of the 2014 paper: here, 64 + 64 numbers.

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

During training, we did not use these loops for the decoder. We gave it the correct earlier digits at each step, not its own guesses. This is called **teacher forcing**, and [Part 1](part-1-the-big-idea.md) shows why it matters so much for the Transformer.

## The bottleneck: one vector for the whole sentence

> [!PAPER] Bahdanau et al. (2015) · §1
> [![The paragraph that names the problem: all the information of the source sentence must be compressed into one fixed-length vector](/img/papers/transformer/pb-bah-issue.png)](/img/papers/transformer/pb-bah-issue.png)
>
> **What it says:** The network must "compress all the necessary information of a source sentence into a fixed-length vector", and the performance of a basic encoder-decoder "deteriorates rapidly as the length of an input sentence increases".
>
> **What it means:**
>
> Imagine that you must translate a long paragraph, but you can read it only once. Then you must close the book and write the translation from a note of 30 words. For a short sentence, the note is enough. For a long sentence, you forget details, and the translation gets worse.
>
> This is the fixed-length vector. It has the same size for a sentence of 5 words and a sentence of 50 words. A longer sentence has more information, but the vector cannot grow. So the quality must drop as sentences get longer, and the measurements showed this.

## Attention: look back at every word

> [!PAPER] Bahdanau et al. (2015) · Abstract
> [![The abstract of the Bahdanau paper: the fixed-length vector is a bottleneck, so the model searches the source sentence for the relevant parts](/img/papers/transformer/pb-bah-abstract.png)](/img/papers/transformer/pb-bah-abstract.png)
>
> **What it says:** "The use of a fixed-length vector is a bottleneck", so the model learns to "(soft-)search for parts of a source sentence that are relevant to predicting a target word".
>
> **What it means:**
>
> The fix is to keep the book open. The encoder no longer gives one vector. It keeps one vector for each source word, called an **annotation** $$h_j$$. When the decoder writes a word, it looks back at all of the annotations and picks the ones that it needs now.
>
> "Soft" is the important word. A hard search would pick exactly one source word. A soft search gives each source word a weight between 0 and 1, and the weights add up to 1. Then it takes the weighted mix. A soft choice has a gradient, so the network can learn where to look with normal backpropagation.

<figure class="fig"><svg viewBox="0 0 760 340" role="img" aria-label="Top: a sequence to sequence model squeezes the whole input into one fixed vector c. Bottom: with attention, the decoder takes a weighted mix of all input vectors, with a new set of weights for each output word."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Seq2seq (2014): everything goes through one vector</text><rect class="box-1" x="40.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="99.5" text-anchor="middle">h1</text><text class="t-muted" x="75.0" y="132.0" text-anchor="middle">the</text><rect class="box-1" x="130.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="165.0" y="99.5" text-anchor="middle">h2</text><text class="t-muted" x="165.0" y="132.0" text-anchor="middle">black</text><line class="edge" x1="112.0" y1="95.0" x2="128.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-1" x="220.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="255.0" y="99.5" text-anchor="middle">h3</text><text class="t-muted" x="255.0" y="132.0" text-anchor="middle">cat</text><line class="edge" x1="202.0" y1="95.0" x2="218.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-on" x="330.0" y="76.0" width="60.0" height="38.0" rx="6"/><text class="t-note" x="360.0" y="99.5" text-anchor="middle">c</text><line class="edge" x1="292.0" y1="95.0" x2="328.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-2" x="440.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="475.0" y="99.5" text-anchor="middle">s1</text><text class="t-muted" x="475.0" y="132.0" text-anchor="middle">le</text><rect class="box-2" x="530.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="565.0" y="99.5" text-anchor="middle">s2</text><text class="t-muted" x="565.0" y="132.0" text-anchor="middle">chat</text><line class="edge" x1="512.0" y1="95.0" x2="528.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-2" x="620.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="655.0" y="99.5" text-anchor="middle">s3</text><text class="t-muted" x="655.0" y="132.0" text-anchor="middle">noir</text><line class="edge" x1="602.0" y1="95.0" x2="618.0" y2="95.0" marker-end="url(#ah)"/><line class="edge" x1="392.0" y1="95.0" x2="438.0" y2="95.0" marker-end="url(#ah)"/><text class="t-tick" x="360.0" y="60.0" text-anchor="middle">fixed size</text><text class="t-title" x="20.0" y="186.0" text-anchor="start">Attention (2015): each output word looks back at every input word</text><rect class="box-1" x="40.0" y="270.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="289.5" text-anchor="middle">h1</text><text class="t-muted" x="75.0" y="322.0" text-anchor="middle">the</text><rect class="box-1" x="130.0" y="270.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="165.0" y="289.5" text-anchor="middle">h2</text><text class="t-muted" x="165.0" y="322.0" text-anchor="middle">black</text><rect class="box-1" x="220.0" y="270.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="255.0" y="289.5" text-anchor="middle">h3</text><text class="t-muted" x="255.0" y="322.0" text-anchor="middle">cat</text><rect class="box-2" x="470.0" y="210.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="505.0" y="229.5" text-anchor="middle">s3</text><text class="t-muted" x="560.0" y="230.0" text-anchor="start">about to write "noir"</text><line class="edge" x1="75.0" y1="268" x2="468" y2="225"/><text class="t-tick" x="100.0" y="256.0" text-anchor="start">α = 0.04</text><line class="path" x1="165.0" y1="268" x2="468" y2="225"/><text class="t-tick" x="190.0" y="252.0" text-anchor="start">α = 0.71</text><line class="edge" x1="255.0" y1="268" x2="468" y2="225"/><text class="t-tick" x="280.0" y="248.0" text-anchor="start">α = 0.26</text><text class="t-note" x="330.0" y="322.0" text-anchor="start">c = 0.04·h1 + 0.70·h2 + 0.26·h3: a new mix for each output word</text></svg><figcaption>Top: in sequence to sequence, every input word must pass through one vector c of a fixed size. Bottom: with attention, the decoder keeps all the input vectors and makes a new mix of them for each word that it writes. The weights are the real numbers from our small example below.</figcaption></figure>

**The equation of attention.** This is the most important equation on this page, because Part 3 builds on it directly.

> [!PAPER] Bahdanau et al. (2015) · §3.1
> [![Equations 5 and 6: the context vector is a weighted sum of annotations, and the weights are a softmax of alignment scores](/img/papers/transformer/pb-bah-context.png)](/img/papers/transformer/pb-bah-context.png)
>
> **What it says:** The context vector $$c_i$$ is "a weighted sum of these annotations", $$c_i = \sum_j \alpha_{ij} h_j$$. The weights are a softmax of scores $$e_{ij} = a(s_{i-1}, h_j)$$, where $$a$$ is an "alignment model which scores how well the inputs around position j and the output at position i match".
>
> **What it means:**
>
> There are three steps, and they are the same three steps in the Transformer. First, **score**: for each source word $$j$$, compute a number $$e_{ij}$$ that says how well it fits what the decoder needs now. The decoder's need is its state $$s_{i-1}$$. Second, **normalize**: the softmax changes the scores into weights that are positive and add up to 1. Third, **mix**: add the annotations, each one multiplied by its weight.
>
> In this paper, the score $$a$$ is a small neural network: $$e_{ij} = v^\top \tanh(W s_{i-1} + U h_j)$$. It is trained together with the rest of the model. The Transformer keeps steps two and three exactly. It changes step one to a dot product, as the box on Luong et al. below shows.
>
> Note what is new. The context vector now has an index $$i$$. Each output word gets its own context, made for that word. The old model had one $$c$$ for all output words.

Here is the calculation by hand, with the dot product as the score so that you can check it. The source "the black cat" has three annotations of 2 numbers: $$h_1 = [1, 0]$$, $$h_2 = [0, 1]$$, $$h_3 = [1, 1]$$. The decoder is about to write "noir", and its state is $$s = [-1, 2]$$.

$$
e = [s \cdot h_1,\ s \cdot h_2,\ s \cdot h_3] = [-1,\ 2,\ 1]
$$

$$
\alpha = \text{softmax}(e) = \frac{[e^{-1},\ e^{2},\ e^{1}]}{e^{-1} + e^{2} + e^{1}} = \frac{[0.37,\ 7.39,\ 2.72]}{10.48} = [0.035,\ 0.705,\ 0.259]
$$

$$
c = 0.035 \cdot [1, 0] + 0.705 \cdot [0, 1] + 0.259 \cdot [1, 1] = [0.295,\ 0.965]
$$

The word "black" gets 70% of the weight, which is what the decoder needs to write "noir". The word "the" gets only 3.5%. Our script printed the same three results.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_look"></div><figcaption>The same three source words, read in two ways. With one vector, everything passes through one small note. With attention, the decoder reads all three, and a thicker line means more weight. Press a button to change the way, and drag to turn the picture.</figcaption></figure>

### Bahdanau's score in code

The hand calculation used the dot product as the score, to keep the numbers small. Bahdanau's own score is the small network $$e_j = v^\top \tanh(W s + U h_j)$$. We write it two ways on the same example. **Method 1** follows the equations one source word at a time. **Method 2** computes all the words at once with matrix products and `torch.softmax`, which is how real code does it.

```python
H = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # annotations of "the", "black", "cat": (3, 2)
s = torch.tensor([-1.0, 2.0])                             # decoder state before "noir": (2,)
Wa = torch.tensor([[1.0, 0.0], [0.0, 1.0]])               # small weights we chose by hand, so you can check
Ua = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
va = torch.tensor([-1.0, 1.0])


def additive_attention_loop(s, H, Wa, Ua, va):
    """Method 1: one source word at a time, exactly as the equations read."""
    e = []
    for h_j in H:                                          # j = 1, 2, 3
        e.append(va @ torch.tanh(Wa @ s + Ua @ h_j))      # a small network gives one score per word
    e = torch.stack(e)                                     # (3,)
    alpha = torch.exp(e) / torch.exp(e).sum()              # softmax: positive, adds up to 1
    c = sum(alpha[j] * H[j] for j in range(len(H)))        # weighted sum of the annotations
    return e, alpha, c


def additive_attention_batched(s, H, Wa, Ua, va):
    """Method 2: the same maths for all words at once, with torch's softmax and a matrix product."""
    e = torch.tanh(s @ Wa.T + H @ Ua.T) @ va               # (3, 2) -> (3,): all scores in one line
    alpha = torch.softmax(e, dim=0)
    return e, alpha, alpha @ H                             # (3,) @ (3, 2) -> (2,)
```

In a trained model, $$W$$, $$U$$ and $$v$$ are learned. Here we chose them by hand, so that you can follow every number: $$W$$ and $$U$$ are the identity matrix, and $$v = [-1, 1]$$. The three steps are the three lines of Method 1: score, softmax, weighted sum.

```text
== 4. Additive attention (Bahdanau): e_j = v . tanh(W s + U h_j), on the page example
  W s = [-1.0, 2.0]; U h_j = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
  tanh(W s + U h_j) = [[0.0, 0.964], [-0.762, 0.995], [0.0, 0.995]]
  scores e = [0.964, 1.757, 0.995]   weights alpha = [0.236, 0.521, 0.243]   context c = [0.479, 0.764]
  batched torch: e = [0.964, 1.757, 0.995]   alpha = [0.236, 0.521, 0.243]   c = [0.479, 0.764]   max difference 0.0e+00
  dot score for comparison: e = [-1.0, 2.0, 1.0]  alpha = [0.035, 0.705, 0.259]  c = [0.295, 0.965]; F.scaled_dot_product_attention (scale 1) c = [0.295, 0.965]
```

Check the score of "black" by hand. $$W s + U h_2 = [-1, 2] + [0, 1] = [-1, 3]$$, and $$\tanh$$ gives $$[-0.762, 0.995]$$. Then $$v^\top$$ of that is $$0.762 + 0.995 = 1.757$$. The loop and the batched version agree exactly. "Black" again gets the largest weight, 52%. It is less sharp than the 70% of the dot score, because $$\tanh$$ squashes every score into a small range.

The last line runs the dot score through PyTorch's `F.scaled_dot_product_attention`, the function that modern Transformer code calls. With the scale set to 1, it gives our hand result, $$[0.295, 0.965]$$. The Transformer's attention is this function, with a scale that [Part 3](part-3-attention.md) explains.

A learner often mixes up the two kinds of score. The additive score needs a small network for every pair of decoder state and source word. The dot score needs one multiplication for each pair, and all pairs together form one matrix product. That difference in cost is why the Transformer chose the dot product.

> [!PAPER] Bahdanau et al. (2015) · §3.1
> [![The paragraph that names the idea: this implements a mechanism of attention in the decoder](/img/papers/transformer/pb-bah-attention.png)](/img/papers/transformer/pb-bah-attention.png)
>
> **What it says:** "Intuitively, this implements a mechanism of attention in the decoder", and it will "relieve the encoder from the burden of having to encode all information" into a fixed-length vector.
>
> **What it means:**
>
> This is where the word **attention** enters machine translation. A person who translates does the same. To write a French word, they look back at the one or two English words that it comes from. They do not keep the whole sentence in their head at once.
>
> The burden moves. Before, the encoder had to pack everything into one vector before the decoder began. Now the encoder only has to describe each word well, in its place. The decoder fetches what it needs, when it needs it.

> [!PAPER] Bahdanau et al. (2015) · Figure 2
> [![Figure 2: BLEU score against sentence length. The attention models stay flat while the plain encoder-decoder models fall as sentences get longer](/img/papers/transformer/pb-bah-figure2.png)](/img/papers/transformer/pb-bah-figure2.png)
>
> **What it says:** The figure shows the BLEU scores of the translations "with respect to the lengths of the sentences".
>
> **What it means:**
>
> BLEU is a score from 0 to 100 that counts how many word groups of a translation also appear in a human translation. Higher is better. The x-axis is the length of the source sentence. "RNNenc" is the old model with one vector, and "RNNsearch" is the model with attention. The number 30 or 50 is the length of the training sentences.
>
> The two old curves fall after about 20 words. RNNenc-30 drops from about 21 to about 2 at 60 words. RNNsearch-50 stays near 26 to 27 from about 15 words up to 60. This one picture is the proof that the fixed vector was the bottleneck, and that attention removes it.

### The same drop on our digit task

We can make a small version of Figure 2 ourselves. We took the digit-reversing model from above and trained a second copy with Bahdanau attention added. The new part is one method of the model. It scores every annotation against the decoder state, takes the softmax, and mixes:

```python
    def context(self, s, ann):                          # s (B, H), ann (B, n, H)
        e = self.va(torch.tanh(self.Wa(s).unsqueeze(1) + self.Ua(ann))).squeeze(-1)   # (B, n)
        alpha = torch.softmax(e, -1)
        return (alpha.unsqueeze(-1) * ann).sum(1), alpha                               # (B, H)
```

This is `additive_attention_batched` from above, for a whole batch `B` and $$n$$ source digits. `ann` holds one annotation per input digit, the encoder state after each step, with the shape (B, n, 64). Both models had the same training: 2,500 steps, lists of 3 to 12 digits. Then we tested each one on 500 new lists of each length:

```text
== 6. The bottleneck: exact-match accuracy on 500 new lists of each length
  same model plus additive attention: 68,364 weights; last loss 0.001; 36 s
  length   no attention   with attention   (whole list right; tokens right)
       4  100.0% (100.0%)   100.0% (100.0%)
       8   95.4% (99.5%)   100.0% (100.0%)
      12   19.2% (89.3%)    97.4% (99.8%)
      16    0.4% (72.7%)    23.4% (91.3%)   longer than any training list
```

The first number in each cell is the share of lists where every digit is right. The number in brackets is the share of single digits that are right. Without attention, the model is perfect at 4 digits and falls to 19.2% at 12 digits. Its summary of 64 + 64 numbers cannot hold 12 digits in order well enough. With attention, it gets 97.4% at 12 digits, because at each step it can look straight at the digit that it needs.

At 16 digits, longer than any list in training, both models fail more often. But attention still gets 91.3% of the single digits right, against 72.7%. This is a toy, and the test gives the decoder the correct earlier digits (teacher forcing), so it measures each step, not free writing. But it shows the same shape as Figure 2: the plain model drops with length, and attention keeps it up.

> [!PAPER] Bahdanau et al. (2015) · Figure 3
> [![Figure 3: four grids of attention weights between English and French words. The bright cells mostly follow the diagonal, with a reversed block where word order changes](/img/papers/transformer/pb-bah-figure3.png)](/img/papers/transformer/pb-bah-figure3.png)
>
> **What it says:** "Each pixel shows the weight $$\alpha_{ij}$$" of source word $$j$$ for target word $$i$$, from black (0) to white (1).
>
> **What it means:**
>
> Each grid is the attention of one sentence. The columns are English words, and the rows are the French words that the model wrote. A white cell means "to write this French word, the model looked at this English word".
>
> Most bright cells are on the diagonal, because English and French often keep the same order. Now look at grid (a). "European Economic Area" becomes "zone économique européenne", in the reverse order. The bright cells make a small reversed diagonal there. Nobody told the model about word order: it learned where to look from the translations alone. This picture is why people believed attention, and the Transformer paper shows the same kind of picture in its appendix.

## Dot-product attention

A few months later, Luong, Pham and Manning tried several score functions. Their results pointed toward the one that the Transformer uses.

> [!PAPER] Luong et al. (2015) · §3.1
> [![Equation 7 of Luong et al.: the alignment vector is a softmax of scores between the current target state and every source state](/img/papers/transformer/pb-luong-score.png)](/img/papers/transformer/pb-luong-score.png)
> [![The three score functions of Luong et al.: dot, general and concat](/img/papers/transformer/pb-luong-score2.png)](/img/papers/transformer/pb-luong-score2.png)
>
> **What it says:** A "global" model will "consider all the hidden states of the encoder", and the score is a "content-based function" with three forms: $$h_t^\top \bar{h}_s$$ (dot), $$h_t^\top W_a \bar{h}_s$$ (general) and $$v_a^\top \tanh(W_a[h_t; \bar{h}_s])$$ (concat).
>
> **What it means:**
>
> The softmax and the weighted sum are the same as in Bahdanau et al. Only the score changes. "Concat" is close to Bahdanau's small network. "Dot" is the most basic one: multiply the two vectors entry by entry and add. Two vectors that point the same way get a large score.
>
> The dot product has a big practical advantage. To score one decoder state against all $$n$$ source states, you do one multiplication of a vector by a matrix. To score all decoder states against all source states, you do one multiplication of two matrices. Graphics cards are made for exactly this operation. The Transformer's scaled dot-product attention in [Part 3](part-3-attention.md) is the "general" form, with learned matrices on both sides and one more scale factor.

## The price of one step at a time

By 2016, the best translation systems were large stacks of LSTMs with attention. They were good, but they were slow to train. The reason is the chain in $$h_t = f(x_t, h_{t-1})$$: step $$t$$ must wait for step $$t-1$$.

> [!PAPER] Wu et al. (2016), GNMT · §8.3
> [![A line from the GNMT paper: it takes around 6 days to train a basic model using 96 NVIDIA K80 GPUs](/img/papers/transformer/pb-gnmt-time.png)](/img/papers/transformer/pb-gnmt-time.png)
>
> **What it says:** "On WMT En→Fr, it takes around 6 days to train a basic model using 96 NVIDIA K80 GPUs."
>
> **What it means:**
>
> GNMT was Google's production translation system in 2016. It had 8 LSTM layers in the encoder and 8 in the decoder, with attention between them. To train it on English to French took almost a week on 96 graphics cards.
>
> A graphics card has thousands of small calculators that work at the same time. It is fast when it can give many independent calculations to them. An RNN gives it one step, waits, then gives it the next step. The batch of sentences runs in parallel, but the words inside each sentence do not. The GNMT paper describes many tricks to win back some parallel work, such as putting each layer on its own card.

We measured the same effect on a laptop CPU. One LSTM layer and one self-attention layer, both with $$d = 512$$, read a batch of 32 sequences of $$n$$ tokens. The LSTM must take $$n$$ steps in a row. Self-attention compares all the tokens in one step.

<figure><img src="/img/papers/transformer/partb-run.png" alt="Terminal output of tx_partb.py: one RNN step by hand, the size of the gradient over 1 to 50 steps for a tanh RNN and two LSTMs, the attention example by hand, and the time of an LSTM and a self-attention layer for 16, 64 and 256 tokens" loading="lazy" /><figcaption>The full output of tx_partb.py, as it ran for this article.</figcaption></figure>

For 256 tokens, the LSTM step loop took 121.6 ms, the built-in `nn.LSTM` took 99.1 ms, and the self-attention layer took 33.0 ms. Both times grow with $$n$$. But the LSTM grows because it needs more steps in a row, and no extra hardware can help with that. Self-attention grows because it does more work in each step, and more hardware does help. On a graphics card, the gap is much larger than on our CPU.

What this run cannot show: these are untrained layers, with no decoder and no training step, on a CPU. It measures one forward pass only. It does not reproduce any number from the papers. [Part 4](part-4-why-self-attention.md) does the full count of operations and steps that the Transformer paper gives in its Table 1.

> [!PAPER] Gehring et al. (2017), ConvS2S · Abstract
> [![The abstract of the ConvS2S paper: an architecture based entirely on convolutions, where computations over all elements can be fully parallelized](/img/papers/transformer/pb-conv-abstract.png)](/img/papers/transformer/pb-conv-abstract.png)
>
> **What it says:** "Compared to recurrent models, computations over all elements can be fully parallelized during training", and "the number of non-linearities is fixed and independent of the input length".
>
> **What it means:**
>
> In May 2017, one month before the Transformer, a team at Facebook removed the recurrence. Their model uses **convolutions**: each layer looks at a small window of neighbour tokens, for example 3 words. All windows of a layer can be computed at the same time, so training is fast. They kept Bahdanau-style attention between the encoder and the decoder.
>
> The second phrase is about the vanishing gradient. In an RNN, the path from the first word to the last word passes through $$n$$ steps, so it gets longer with the sentence. In ConvS2S, the path has a fixed number of layers. But there is a cost: a window of 3 words means that two words far apart need many layers to meet. The Transformer's answer is to let every word look at every other word in one layer.

## What the Transformer keeps, and what it drops

Now you can read the Transformer paper as an answer. It keeps the **encoder and decoder** of sequence to sequence, and the **next-word loss** of the decoder. It keeps **attention** from the 2015 paper, with the dot-product score that Luong's paper tested. And it keeps the goal of ConvS2S: **all positions at once** in training.

It drops the recurrence completely. There is no $$h_{t-1}$$ in any equation. Inside one sentence, words find each other with attention too. Each word of the input attends to the other words of the input, and this is **self-attention**.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="What the Transformer keeps from older models, what it drops, and what is new."><path class="sk-f3" d="M26 14L280 14Q292 14 292 26L292 264Q292 276 280 276L26 276Q14 276 14 264L14 26Q14 14 26 14Z"/><path class="sk-l3" d="M24.2 12.9 C78.4 15.7, 127.7 15.5, 278.6 12.9 M25.5 13.9 C113.9 16.4, 204.1 16.4, 279.9 13.3 M280 14 C287.1 12.6, 291.7 17.7, 292.5 27.7 M280.7 14.6 C290.4 13.5, 292.5 17.7, 292.7 28.2 M292 27.6 C293.4 101, 293.9 173, 291.7 265.7 M291.4 26.1 C289.5 90.3, 290.6 153.2, 292.3 264.7 M292 264 C290.6 271.7, 287.1 275.9, 278.7 278.2 M293.3 264.6 C290.9 270.7, 285.5 277, 277.7 273.7 M280.1 275.6 C188.1 278.3, 93.3 276.9, 27.8 277 M279.2 276.8 C218.8 275.2, 156.6 275.5, 26.8 275.8 M26 276 C19.6 277.8, 16 271.5, 12.3 262.6 M27.5 274.3 C18.5 278.1, 13 273.1, 16.3 265.2 M13.6 265.4 C15.6 183.5, 15.3 107.5, 14.4 27.1 M13.6 263.1 C12 175.3, 12.4 88.1, 14.3 26.5 M14 26 C14.7 19.7, 18.5 12.4, 27.3 12 M14.8 27.6 C15.5 17.3, 18.8 14.8, 27.6 15.7 M26 14 C26 14, 26 14, 26 14 M26 14 C26 14, 26 14, 26 14"/><path class="sk-fbad" d="M320 14L574 14Q586 14 586 26L586 264Q586 276 574 276L320 276Q308 276 308 264L308 26Q308 14 320 14Z"/><path class="sk-lbad" d="M320.8 15.5 C370.3 11.7, 423 12.5, 573.7 15 M319.8 13.2 C414.6 12.3, 508.1 13.6, 574.3 13.1 M574 14 C583.8 12.1, 586 16.7, 586.9 24.5 M573.8 14.4 C580.8 15.2, 584.8 18.7, 587.1 27.4 M586.2 24.4 C586.2 83.1, 587.3 139.8, 584.3 265.7 M586.2 26.2 C586.4 78.9, 585.8 130.4, 585.2 263.9 M586 264 C586.7 270, 580.6 278.1, 572.8 275.7 M587.1 262.5 C587.3 272.3, 581.7 276.1, 573.9 278 M572.9 276.3 C475.5 275.1, 375.9 276.6, 321.8 277.4 M574.5 276.8 C504.2 276.1, 432.6 275.7, 320 275.9 M320 276 C314.1 275.9, 310 269.9, 309.5 262.1 M318.3 274.4 C312.9 277.3, 307.9 272.9, 306.6 262.8 M306.8 262.7 C306.9 194.8, 307.6 123.6, 308.7 27.5 M308.2 263.6 C307.3 197, 306.7 130.8, 307.9 25.4 M308 26 C309.1 15.8, 313.6 13.1, 318.6 13.9 M309.2 26.9 C309.4 16.1, 311.1 12.4, 320 13.5 M320 14 C320 14, 320 14, 320 14 M320 14 C320 14, 320 14, 320 14"/><text class="sk-t sk-c3 sk-b" x="153" y="50" font-size="24" text-anchor="middle">keeps</text><text class="sk-t sk-cbad sk-b" x="447" y="50" font-size="24" text-anchor="middle">drops</text><path class="sk-l3 sk-thick" d="M31.8 98.4 C34.2 98.7, 34.4 101.5, 40 105.7 M32.1 98.2 C34.9 100.7, 38.3 104.4, 40 106.5"/><path class="sk-l3 sk-thick" d="M37.9 105.6 C40.9 104.4, 45.6 99.8, 51.9 90.1 M40.1 105.6 C41.8 101.3, 45.4 97.8, 53.1 88.6"/><text class="sk-t" x="66" y="94" font-size="20" text-anchor="start">an encoder</text><text class="sk-t" x="66" y="118" font-size="20" text-anchor="start">and a decoder</text><path class="sk-l3 sk-thick" d="M32.9 163.2 C33.9 166.1, 36.2 167.8, 39.1 172.2 M32.5 164.5 C34.2 166.4, 36 168.1, 39.3 172.2"/><path class="sk-l3 sk-thick" d="M39.8 173.7 C40.6 168.5, 44.7 166.3, 54.5 152.6 M38.6 172.2 C43.5 168.2, 46.9 162.7, 54 154"/><text class="sk-t" x="66" y="160" font-size="20" text-anchor="start">attention:</text><text class="sk-t" x="66" y="184" font-size="20" text-anchor="start">score, weigh, mix</text><path class="sk-l3 sk-thick" d="M31.5 230.3 C33.3 231, 35.4 234, 40.5 238.7 M31.7 229.7 C33.8 232.6, 35.5 234, 39.8 237.9"/><path class="sk-l3 sk-thick" d="M37.3 237.4 C44.2 232.5, 43.4 232.8, 52.8 219.4 M39.4 238.8 C42.9 233.2, 48.4 227.9, 55 219.5"/><text class="sk-t" x="66" y="226" font-size="20" text-anchor="start">all positions at</text><text class="sk-t" x="66" y="250" font-size="20" text-anchor="start">once in training</text><path class="sk-lbad sk-thick" d="M328.9 88.3 C330.2 95, 333.9 94.5, 344.1 108.1 M328.3 90 C333.9 95.3, 337.6 99.8, 343.2 105.2"/><path class="sk-lbad sk-thick" d="M343.7 91.6 C341.7 93.9, 338.7 94.6, 329.4 106.3 M344.7 89.2 C338.4 95.5, 333.4 101.9, 327.7 104.9"/><text class="sk-t" x="360" y="94" font-size="20" text-anchor="start">reading word</text><text class="sk-t" x="360" y="118" font-size="20" text-anchor="start">after word</text><path class="sk-lbad sk-thick" d="M326.4 156.4 C329.6 159.1, 332.7 161, 342.4 170.5 M329.1 156.5 C333.3 161.8, 339.1 167.9, 344.1 172.9"/><path class="sk-lbad sk-thick" d="M345.6 155.3 C341.1 158.2, 337.5 161.3, 327.7 173.2 M343.3 155.7 C339 161.9, 332.5 167.8, 328.6 172.6"/><text class="sk-t" x="360" y="160" font-size="20" text-anchor="start">the note that goes</text><text class="sk-t" x="360" y="184" font-size="20" text-anchor="start">from step to step</text><path class="sk-lbad sk-thick" d="M328.3 220.1 C333.4 223.1, 335.9 227.5, 345 237.4 M327.6 220.9 C331.6 224.7, 334.1 229.2, 345.1 238.3"/><path class="sk-lbad sk-thick" d="M343.1 223.4 C340.4 226.4, 336.4 227.5, 325.9 240 M344 222.3 C340.2 224.8, 337.6 229.1, 327.3 238.1"/><text class="sk-t" x="360" y="226" font-size="20" text-anchor="start">waiting for the</text><text class="sk-t" x="360" y="250" font-size="20" text-anchor="start">step before</text><path class="sk-f1" d="M26 296L574 296Q586 296 586 308L586 372Q586 384 574 384L26 384Q14 384 14 372L14 308Q14 296 26 296Z"/><path class="sk-l1 sk-hatch" d="M16.7 299.4 C16.7 299.4, 16.7 299.4, 16.7 299.4 M16.7 299.4 C16.7 299.4, 16.7 299.4, 16.7 299.4 M16.2 313.5 C21 310.6, 22.1 306.4, 28.6 299.4 M16.8 313.2 C22.1 308.9, 25.2 302.9, 27.9 300.2 M15.2 326.7 C24.3 317.5, 32.1 306.6, 42.9 296.9 M17 326.1 C22.4 319.1, 28.6 312, 41 298.8 M15.4 338.6 C29.6 325.3, 43 313.1, 52.9 298.3 M16.3 340.2 C26.5 329.6, 36.4 317.8, 52.9 297.9 M18 354.5 C29.9 339.2, 40.7 324.5, 67 299.8 M17.7 353.2 C31.3 338.3, 46.3 320.4, 64 299.2 M19.3 367.4 C38.5 340.2, 60.7 315.5, 75.2 296.8 M16.2 367.1 C40.6 340.8, 65 315.2, 77.5 298.6 M18.4 379.6 C40.9 351.4, 63.1 325.5, 86.3 299.5 M17.4 380.7 C40.3 354.4, 63.4 329.7, 88.2 299.2 M30.3 382.4 C42.6 364.1, 61.9 344.3, 100.7 301 M29 380.9 C53.8 352.9, 78.9 323.9, 99.4 299.7 M40.3 379.4 C59.6 358.3, 81.9 334.7, 112.9 300.5 M39.9 381.4 C60.6 359, 80.1 336.7, 113.1 298 M51.7 381.1 C75.6 359.5, 94.3 333.2, 123.9 298.4 M52.8 380.5 C70.9 360.8, 90.2 339.2, 124.7 299.6 M63.5 379.4 C89.9 349.6, 117.2 320.3, 138.5 298.2 M64.5 381.1 C91.1 349.8, 116.3 321.9, 136.7 299.7 M77 379.1 C102.3 354.5, 123.2 327.1, 148.6 299.9 M77.3 381.7 C103.2 349.7, 130.8 320.2, 148 299 M87.6 379.3 C112.4 357.1, 131 333.4, 161.1 297.3 M88.8 380.8 C109.7 355.2, 132.1 331.9, 159 299.3 M99.7 383.2 C118.1 361.1, 136 341.1, 170.4 299.9 M101.1 381.7 C117.7 361.8, 135.6 341, 172.5 298.1 M112.6 380.2 C138.6 348.3, 166.6 317.8, 183.8 298.2 M112.8 380.4 C128.5 362.1, 146.5 343.1, 184.6 299.3 M123.3 382.4 C148.8 354.1, 175.9 322.7, 198 298.7 M125.5 380.7 C151.5 352, 177.8 320.2, 196 299.1 M138.7 379.9 C162.7 352.4, 189.5 319.3, 209.7 299.2 M137.5 380.2 C150.8 364, 167.2 348, 209.1 299.4 M146.4 381.8 C168.5 358.4, 186.2 338.8, 220.4 300.7 M149.4 380.9 C171.5 355.5, 193.2 329.7, 220.2 299.7 M159.2 380.4 C184.7 352.3, 211.1 319.3, 232.1 301 M159 382.2 C180.5 358.4, 199 336.4, 231 300.2 M171.4 379.5 C200.2 350.6, 227.2 317.6, 244.9 297.6 M172.3 380.7 C189.5 363.2, 205.4 345.8, 244.1 299.4 M186.2 379.9 C208.6 357, 229.2 327.1, 256.7 298 M184 381.7 C200.5 361.6, 218.3 343.6, 254.6 299.6 M195.1 380.9 C213.2 360.3, 233.1 340.5, 268.4 297.7 M195.2 380.3 C217.4 356.5, 238.9 331.7, 267 298.8 M207.9 380 C231.8 351.6, 260.5 323.1, 277.4 297.7 M208.3 381.6 C229.2 355.9, 248.3 334.4, 278.7 298.6 M220.6 382.3 C236.2 367.2, 248.2 348.4, 290.6 299.8 M219.9 380.7 C242.1 354.7, 264.8 328.3, 291.5 298.9 M232.8 381.6 C250.2 359.5, 265.9 344.1, 303.3 299.3 M231.2 380.6 C257 353, 281.4 325, 303.6 300.1 M243.8 380.6 C264.7 360.1, 281.6 336, 313.3 297.2 M243.5 380.3 C265.2 355.5, 285.4 330.5, 315.7 299.5 M254 380 C277 355.5, 299.8 331.2, 326.6 297.5 M256.4 381 C278.6 352.2, 303.9 324.7, 327.8 298.5 M265.9 381.3 C289.5 357, 311 329.6, 339 297.7 M267.7 380.6 C287.5 357.9, 307.2 335.1, 339.2 298.8 M278.8 380.7 C307 350, 334.4 318, 352.6 298.2 M279.9 380.8 C303 354.5, 326.3 327, 352 299.4 M292.3 379.3 C314.1 358.6, 331.8 332.3, 361.8 297.2 M292.1 380.2 C314.4 353.7, 337.4 327.8, 361.7 300.2 M301.2 381.7 C326.7 352.9, 354.2 319.2, 372.5 301.1 M302.4 381.5 C330.3 350.5, 357.5 318.1, 375 300 M314.3 380.7 C343.5 349.5, 366.2 320.9, 384.8 297.2 M314.3 381.1 C332.1 359.6, 351.5 338.4, 385.9 298.9 M328.8 382.1 C346.7 358.3, 369.3 331.8, 398.6 299.3 M327.8 380.5 C348 358.3, 370.8 333.6, 399.6 299.4 M340 380.5 C352.9 361.3, 371.3 346.7, 409.2 298.5 M340.2 380.2 C354.1 365.1, 367.9 349.4, 410.5 297.8 M350 380.2 C373.1 353, 397 323.3, 422.2 300 M351.4 380.7 C368 360, 386.6 339.2, 422.2 300.4 M360.9 379.3 C385.7 355.7, 410 331.7, 434.8 300.6 M362.9 382.5 C380.1 363.5, 395.2 343, 433.2 300 M373.4 382.3 C398 357.8, 418.5 330, 447.6 298.8 M374.1 380.9 C404.4 348.3, 432.6 315.9, 445.4 298 M385.7 379.3 C404.2 360.2, 423.3 335.8, 459.1 298 M386.2 380.9 C408.1 356.7, 428.3 334.7, 458.1 298.9 M401 380.4 C426.4 349.4, 457.2 314.9, 471.9 300.3 M398.9 381.2 C416.7 359.6, 434.2 337.9, 470.9 299.3 M411.7 382.6 C429.1 359.6, 446.4 338.6, 480.3 299.6 M410.5 380.3 C430.6 357.1, 449.1 334, 482 299.1 M422.3 380.9 C439.1 360.9, 453.8 344.4, 493.8 300.7 M423.5 381.8 C444.5 355.6, 464.7 334, 493.2 299.6 M433.3 383 C463.6 347.6, 491.2 317.4, 505.6 297.7 M433.4 380.6 C462.7 351.9, 489.4 319.2, 506.2 300 M444.8 382.9 C462.6 364.2, 476.4 347, 517.5 300.5 M445.8 382.2 C470.5 350.6, 496.4 321.8, 518 299.5 M459.3 383.2 C488.2 351.3, 511.7 318.4, 529.5 299.5 M457.5 380.2 C482.7 352.5, 506.2 324.6, 530.6 298.6 M471.8 382.2 C498.2 349.9, 526.4 315.2, 542.4 298.1 M471.3 381.8 C490.2 357.3, 509.6 335.1, 542.3 299.3 M480.5 379.3 C499.4 360.7, 518.1 337.8, 553.4 297.8 M482.8 381.7 C508.1 349.5, 535 319, 553.3 298.1 M496.1 382.4 C520.6 347.1, 548 319.4, 567.2 299.1 M494.7 381.6 C511.6 363, 528.6 343.5, 565.7 300 M504.3 383.1 C525.2 358.6, 541.9 337.1, 577 297.6 M505.7 381.7 C522 361.8, 539.1 342.6, 578.1 299.4 M517.4 382.2 C537 361.7, 551.3 342.7, 583.7 304.5 M518.5 380.2 C540.6 354.5, 563.2 327.5, 583.5 306.8 M528.8 382.4 C547.5 363.2, 561 342.5, 584.6 319.3 M530.4 380.9 C542.5 368.8, 552.4 355.6, 584.2 318.5 M542.5 383.2 C551.3 367.8, 565.8 356, 583.9 331.5 M543 380 C557.4 363.6, 572.6 344.6, 583.6 332.5 M553.4 382.6 C564.3 367.5, 573.8 358.2, 585.5 346.6 M553.6 380.9 C563.1 371.8, 569.9 360.9, 583.3 347.2 M564.5 380.6 C568.2 376.1, 576.4 371.1, 582 359 M564.6 382.1 C572.3 373.6, 578.7 365.6, 583.3 359.9 M578.2 381.1 C578.2 379.1, 579.4 378.7, 582.4 374.2 M577.6 380.9 C579.8 379.1, 581.8 376.7, 583.3 374.5"/><path class="sk-l1" d="M26.4 295.7 C135.2 297.4, 246 297.5, 574.2 295.4 M26.3 296.4 C174.1 295, 322 294.7, 574.1 295.8 M574 296 C582 295.8, 585.5 298, 587.9 309.9 M575.2 297.5 C580.6 296.1, 585.8 300, 588.4 308.7 M586.2 309.9 C584.6 324.2, 587.2 341.6, 587.6 373.7 M587 308.5 C587.5 330, 587.2 353.5, 585.8 371.5 M586 372 C583.9 381.8, 583.1 385.8, 574.5 383.6 M585.2 371.8 C585 377.7, 581.8 386.2, 574.2 386.4 M573.6 383.8 C398.5 387.3, 224.8 386.7, 26.8 383.9 M574.3 384.3 C375.7 381.9, 178.2 382.1, 25.9 383.8 M26 384 C18.9 383.1, 15.6 381.3, 12.2 371.7 M27.3 383.4 C19.9 384.4, 11.9 378, 12.2 373.2 M16.1 373.9 C13.6 350.9, 13.5 325, 15.7 308 M13.2 371.5 C13.7 358.2, 14 344.5, 14.5 308.4 M14 308 C12.1 301.2, 16.3 296.2, 27.2 296.2 M12.4 307.7 C13.4 301.8, 18.7 296.1, 24 293.9 M26 296 C26 296, 26 296, 26 296 M26 296 C26 296, 26 296, 26 296"/><text class="sk-t sk-b" x="300" y="334" font-size="20" text-anchor="middle">new: self-attention</text><text class="sk-t" x="300" y="359.6" font-size="20" text-anchor="middle">the words of one sentence look at each other</text></svg><figcaption>In short: the ideas of the older models that stay in the Transformer, the ones that go, and the one that is new.</figcaption></figure>

The title says it directly: attention is all you need. [Part 1](part-1-the-big-idea.md) starts there.

> [!TAKEAWAYS] Key takeaways
> - **An RNN reads one token at a time:** $$h_t = \tanh(W x_t + U h_{t-1} + b)$$. Step $$t$$ must wait for step $$t-1$$, so the words of a sentence cannot be processed in parallel.
> - **A plain RNN forgets.** The learning signal is multiplied once for each step. In our untrained tanh RNN it fell from about 4 to $$2 \times 10^{-16}$$ over 50 steps.
> - **An LSTM adds a cell and gates.** Along the cell, the signal is multiplied only by the forget gate. With the gate near 0.95, our signal stayed near 2 for 50 steps.
> - **Sequence to sequence (2014)** used one LSTM to read and one to write. The whole source sentence had to fit into one vector of a fixed size, and long sentences suffered.
> - **Attention (2015)** keeps one vector for each source word and makes a new weighted mix for each output word: score, softmax, weighted sum. In our example, "black" got 70% of the weight for "noir".
> - **The dot-product score (Luong et al., 2015)** turns attention into matrix multiplications, which graphics cards do very fast.
> - **Each of these models fits in a few lines of code.** Our own RNN cell, LSTM cell and additive attention gave the same numbers as PyTorch's `nn.RNNCell`, `nn.LSTMCell` and batched code, with a difference of 0.
> - **The bottleneck is measurable.** On our digit-reversing toy, the model without attention got 19.2% of 12-digit lists right, and the model with attention got 97.4%.
> - **Recurrence was the last obstacle.** GNMT needed 6 days on 96 GPUs. ConvS2S removed recurrence with convolutions, and the Transformer removed it with attention alone.

All the code of this page is in two scripts. `tx_partb.py` makes the chart and the timing. `tx_partb_scratch.py` has the cells, the gradient by hand, attention and the digit model.

**Next:** [Part 1](part-1-the-big-idea.md) reads the title, the abstract, the introduction and the background section of the paper.

## The paper and the code

[Paper (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762) · [tensor2tensor (original code)](https://github.com/tensorflow/tensor2tensor) · [Our code for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

Earlier papers: [Sutskever et al. 2014](https://arxiv.org/abs/1409.3215), [Bahdanau et al. 2015](https://arxiv.org/abs/1409.0473), [Luong et al. 2015](https://arxiv.org/abs/1508.04025), [Wu et al. 2016](https://arxiv.org/abs/1609.08144), [Gehring et al. 2017](https://arxiv.org/abs/1705.03122)
