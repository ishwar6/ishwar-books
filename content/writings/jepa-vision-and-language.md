---
title: "VL-JEPA: Answer With a Meaning First"
description: "How VL-JEPA answers questions about video by predicting the meaning of the answer, what that saves, where it wins, and where language models stay ahead."
date: 2027-01-02
tags: [jepa, computer-vision, nlp]
series: "JEPA, From the Ground Up"
motif: graph
accent: "#4fd1a1"
series_part: 29
---
You film a hand on a light switch and ask: "What will happen here if I flip this light switch down?" One person answers "the lamp is turned off". Another answers "room will go dark". Both are right, and the two answers do not share a single word.

A model that is trained to write text is also graded on the exact wording, and not only on the meaning. **VL-JEPA** (December 2025, Meta FAIR with three universities) learns something else. It predicts one point, the meaning of the answer, and both sentences should lie close to that point. In one test on long videos this let the authors write captions 2.85 times less often with the same score.

> [!TIP] The whole idea in one minute
> A normal vision and language model turns a video and a question into words. VL-JEPA turns them into the **embedding** of the answer. Words come later, from a small decoder, and only when somebody needs them. Training compares embeddings with a contrastive loss, so this JEPA does push other answers away. It is strong at finding and naming what happens in a video. It does not replace a model that reasons in text, and its authors say so.

## Two right answers, one target

Take the two answers as words. They share none, so a word by word comparison sees no link between them. The wrong answer "the lamp is turned on" looks much closer to the first one. A model that predicts tokens can learn both answers, but it has to spend capacity on the choice of words.

Now take them as embeddings from a text encoder. A good text encoder puts sentences with the same meaning near each other. The many correct answers become one small area, and one guess can sit in the middle of it.

This closeness is learned, and it is far from perfect. The paper tests whether a sentence is closer to its paraphrase than to a misleading sentence with similar words. VL-JEPA passes in 63.9% of the cases on one test and in 42.9% on another. Both are better than the rivals in the paper.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Two correct answers to one question. As words they share nothing and stand far apart. As embeddings they lie close together, and one guess can sit near both."><text class="sk-t sk-b" x="150" y="32" font-size="20" text-anchor="middle">as words</text><text class="sk-t sk-b" x="450" y="32" font-size="20" text-anchor="middle">as embeddings</text><path class="sk-l0 sk-dash" d="M298.2 18.9 C302.1 71.3, 300.6 122.3, 298.6 274.9 M299.5 19.9 C300.3 109.2, 301.6 198.7, 299.9 275.4"/><path class="sk-f3" d="M32 62L268 62Q280 62 280 74L280 102Q280 114 268 114L32 114Q20 114 20 102L20 74Q20 62 32 62Z"/><path class="sk-l3" d="M32.8 63.6 C78.7 59.7, 127.8 60.5, 267.7 63.1 M31.8 61.2 C120 60.4, 206.7 61.7, 268.3 61.1 M268 62 C277.8 60.1, 280 64.7, 280.9 72.5 M267.8 62.4 C274.8 63.2, 278.8 66.7, 281.1 75.4 M280.3 72.1 C278.5 81.2, 279.8 87.9, 278 104 M280.3 74.3 C280.1 80.6, 279.4 85.4, 279 101.9 M280 102 C280.7 108, 274.6 116.1, 266.8 113.7 M281.1 100.5 C281.3 110.3, 275.7 114.1, 267.9 116 M266.8 114.3 C176.5 113.1, 83.9 114.6, 33.8 115.5 M268.5 114.8 C203.2 114.1, 136.6 113.7, 32 113.9 M32 114 C26.1 113.9, 22 107.9, 21.5 100.1 M30.3 112.4 C24.9 115.3, 19.9 110.9, 18.6 100.8 M18.6 100.5 C20 94.6, 20.8 84.9, 20.8 75.8 M20.2 101.5 C20 93.8, 19.3 86.5, 19.9 73.2 M20 74 C21.1 63.8, 25.6 61.1, 30.6 61.9 M21.2 74.9 C21.4 64.1, 23.1 60.4, 32 61.5 M32 62 C32 62, 32 62, 32 62 M32 62 C32 62, 32 62, 32 62"/><text class="sk-t" x="150" y="94.8" font-size="20" text-anchor="middle">the lamp is turned off</text><path class="sk-f3" d="M32 190L268 190Q280 190 280 202L280 230Q280 242 268 242L32 242Q20 242 20 230L20 202Q20 190 32 190Z"/><path class="sk-l3" d="M31.7 190.6 C80.2 189, 125.5 190.9, 268.8 189.6 M32.1 190.4 C124.5 189.7, 217.8 190.5, 268.7 190.7 M268 190 C276.1 192, 280.3 196.1, 281.3 201.7 M267 190.1 C276.2 187.9, 282.1 195.7, 281.6 202.7 M280.6 200.7 C280.8 211.6, 278.5 223.5, 280.8 232 M279 202.5 C280.4 212.8, 279.8 223.8, 279.9 228.9 M280 230 C278.3 238.8, 274.2 241.8, 266.9 243.6 M281 230.8 C278.6 239.9, 277.9 241.2, 270.1 243.3 M269.2 243.1 C217.4 243.3, 167.7 244, 33.8 240.2 M268 242.8 C195.2 241.2, 121.6 241.9, 31.2 242 M32 242 C22.3 240, 22 238.6, 20.4 232 M31.4 240.4 C25.4 242.5, 20.8 238.7, 20.1 231.5 M21.9 229.7 C18 221.9, 20 216.9, 21.2 199.9 M20.9 230.2 C20.5 219, 20.8 208.2, 19.5 202.1 M20 202 C21.5 192.4, 22.2 189.8, 32.4 191.8 M21.7 202.2 C21.2 196, 26.5 191.1, 30.4 192.2 M32 190 C32 190, 32 190, 32 190 M32 190 C32 190, 32 190, 32 190"/><text class="sk-t" x="150" y="222.8" font-size="20" text-anchor="middle">room will go dark</text><path class="sk-lbad sk-thick" d="M128.4 121.6 C129.2 135.8, 131 146.8, 127.9 184.1 M130.6 121.6 C129.9 133.9, 130.4 147, 129.1 182.6"/><path class="sk-lbad" d="M130.6 181.5 C128.8 180.1, 128 177.9, 123 171 M130.3 182.4 C128.8 179.8, 127.3 177.1, 123.1 171"/><path class="sk-lbad" d="M130.1 182.6 C130.7 179.8, 132.5 178.1, 136.9 170.4 M129.7 182.1 C131.8 179.4, 133.4 176.3, 136.7 170.9"/><text class="sk-t sk-cbad" x="216" y="158" font-size="20" text-anchor="middle">no word shared</text><circle class="sk-f3" cx="424" cy="130" r="12"/><path class="sk-l3" d="M426 119.5 C428.5 119.8, 431.9 121.5, 433.4 123 C434.9 124.5, 435.2 126.3, 435.1 128.6 C434.9 130.9, 434 134.6, 432.5 136.6 C430.9 138.7, 427.9 140.5, 425.7 140.9 C423.5 141.3, 421.4 140.2, 419.2 139.1 C417.1 138.1, 413.6 137, 412.5 134.7 C411.5 132.5, 412.1 127.8, 413 125.6 C413.9 123.3, 415.7 122.3, 418 121.3 C420.4 120.3, 425.5 119.9, 427.1 119.7 C428.7 119.4, 427.7 119.8, 427.5 119.7 M418.4 120.6 C420.2 119.2, 423.6 117.5, 425.7 118 C427.8 118.6, 429.5 121.8, 431.2 123.9 C433 126, 436 128.1, 436.1 130.5 C436.1 132.9, 433.5 136.7, 431.6 138.3 C429.6 139.9, 426.4 139.8, 424.4 140.3 C422.5 140.8, 421.5 142.2, 419.8 141.4 C418.1 140.5, 415.2 137.9, 414.4 135.1 C413.5 132.3, 414.1 127.1, 414.6 124.6 C415 122, 416.5 120.7, 417 120 C417.4 119.2, 416.8 120, 417.4 120.1"/><circle class="sk-f3" cx="478" cy="168" r="12"/><path class="sk-l3" d="M475.4 157.5 C477.4 157.1, 481.2 156.8, 483.4 157.9 C485.6 159, 488.1 161.8, 488.8 164.2 C489.5 166.6, 488.2 170.1, 487.5 172.3 C486.7 174.4, 486 176.1, 484.1 177.3 C482.2 178.5, 478.5 179.8, 476.1 179.6 C473.6 179.4, 471.2 178.2, 469.5 176.1 C467.9 174, 466.1 169.6, 466.2 167 C466.3 164.4, 468.4 162.1, 470.2 160.5 C471.9 158.8, 475.3 158, 476.6 157.3 C477.9 156.6, 478.1 156.3, 478.1 156.2 M481.5 158.5 C483.2 159.1, 485.4 160.2, 486.7 162.4 C488.1 164.7, 489.8 169.9, 489.7 172.2 C489.6 174.5, 487.8 175, 486 176.3 C484.1 177.5, 481.4 179.2, 478.5 179.5 C475.7 179.7, 470.6 179.1, 468.9 177.5 C467.2 176, 468.3 172.6, 468.1 170 C467.9 167.4, 466.7 164.4, 467.7 162 C468.7 159.6, 471.7 156.4, 474.1 155.6 C476.5 154.8, 480.8 156.9, 482.2 157.1 C483.6 157.3, 482.8 156.6, 482.7 156.9"/><circle class="sk-f2" cx="448" cy="156" r="10"/><path class="sk-l2" d="M443.9 146 C445.7 145.1, 448.6 146.8, 450.6 147.6 C452.6 148.5, 454.8 149.5, 456 151.1 C457.2 152.7, 458.2 155.2, 457.9 157.3 C457.7 159.3, 456.1 162.4, 454.6 163.6 C453.1 164.9, 451 165, 448.9 165 C446.9 164.9, 443.9 164.3, 442.1 163.1 C440.3 162, 438.7 160, 438.1 158 C437.5 156, 437.3 152.9, 438.5 151.1 C439.6 149.4, 443.4 148.5, 444.8 147.6 C446.2 146.7, 446.8 145.8, 446.9 145.7 M451.4 145.1 C453.6 145.6, 455.5 148.5, 456.4 150.2 C457.3 151.9, 456.8 152.9, 456.8 155.1 C456.8 157.3, 457.7 161.8, 456.5 163.4 C455.2 165, 451.7 164.4, 449.2 164.5 C446.8 164.6, 443.2 165, 441.7 164 C440.2 163, 440.6 160.7, 440.3 158.6 C440 156.5, 439.3 153.7, 440 151.7 C440.7 149.6, 442.9 147.2, 444.7 146.2 C446.5 145.3, 449.8 146.2, 451 146.1 C452.2 146.1, 451.8 145.6, 451.8 145.7"/><text class="sk-t sk-c3" x="414" y="104" font-size="20" text-anchor="middle">lamp off</text><text class="sk-t sk-c3" x="520" y="206" font-size="20" text-anchor="middle">room dark</text><path class="sk-l2 sk-thick" d="M387.7 237.6 C399.2 223.3, 409.4 207.6, 439.4 170.3 M388.7 235.2 C405.7 213.5, 423.2 192, 437.7 168.9"/><path class="sk-l2" d="M437.4 170.2 C437.2 172.5, 436.8 174.6, 436 182.4 M438.4 170.2 C437.3 174.6, 436.8 179.4, 436.7 183.2"/><path class="sk-l2" d="M438.6 169.7 C435.7 170.6, 433.1 171.5, 425.8 175.2 M437.7 169.9 C433.7 171.8, 429 173.5, 426.1 175"/><text class="sk-t sk-c2 sk-b" x="374" y="258" font-size="20" text-anchor="middle">one guess</text><text class="sk-t sk-b" x="300" y="312" font-size="21" text-anchor="middle">same meaning, so one target area and not two</text></svg><figcaption>The example from the paper. As word sequences the two answers have nothing in common. As embeddings they are neighbours, and one guess is close to both.</figcaption></figure>

This is the argument of [predicting meaning](jepa-predict-the-meaning.md), moved to language. Pixels have details that do not matter, such as the grain of a table. Sentences have them too: word order, style, a synonym. The paper calls the token target "ill-posed" for this reason, which means that one input has several acceptable outputs.

There is a condition. It works if the acceptable answers mean nearly the same. If they mean different things, such as "left" and "right", the middle is no answer. The page on [JEPA for text](jepa-text.md) is about that case.

## The four parts

Write $$x$$ for the video and $$y$$ for the answer. The question is a second input. The paper writes $$S_V$$, $$\hat S_Y$$ and $$S_Y$$ for the embeddings. We keep our letters: $$\hat s_y$$ is the predicted embedding of the answer, and $$s_y$$ is the true one.

| Part | What it is | Size | Trained? |
|---|---|---|---|
| X-encoder | V-JEPA 2, ViT-L, 256 × 256 pixels | 304M | frozen, except in the last phase |
| Predictor | the last 8 layers of Llama-3.2-1B | 490M | yes |
| Y-encoder | starts from EmbeddingGemma-300M | about 300M | yes, 20 times slower |
| Y-decoder | turns $$\hat s_y$$ into words | size not given | not part of the main training |

The paper gives 1.6 billion parameters for the whole model. The predictor reads the video tokens and the tokens of the question together. Its causal mask is switched off, so each token may look at all others. The outputs are averaged and mapped to a vector with 1,536 numbers. The Y-encoder maps the answer into the same space.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="The four parts of VL-JEPA. The video goes through an encoder with 304 million numbers, frozen for most of the training, then with the question into a predictor with 490 million. The answer goes through a text encoder. The two embeddings meet in the loss. A decoder writes words only when needed."><path class="sk-f1" d="M26 24L122 24Q134 24 134 36L134 62Q134 74 122 74L26 74Q14 74 14 62L14 36Q14 24 26 24Z"/><path class="sk-l1" d="M23.8 22.6 C47.1 24.9, 64.5 24.6, 120.3 22.6 M25.4 23.8 C58.5 24.9, 93.8 24.9, 121.9 23.2 M122 24 C129.1 22.6, 133.7 27.7, 134.5 37.7 M122.7 24.6 C132.4 23.5, 134.5 27.7, 134.7 38.2 M134 37.9 C134.6 45.9, 135.2 52.2, 133.6 64 M133.3 36.1 C133.1 43.5, 134.4 49.2, 134.4 62.9 M134 62 C132.6 69.7, 129.1 73.9, 120.7 76.2 M135.3 62.6 C132.9 68.7, 127.5 75, 119.7 71.7 M122.2 73.5 C88 75.5, 50.4 73.8, 28.2 75.3 M121 75 C99.2 73.6, 75.1 74, 27 73.8 M26 74 C19.6 75.8, 16 69.5, 12.3 60.6 M27.5 72.3 C18.5 76.1, 13 71.1, 16.3 63.2 M13.6 63.7 C16.1 51.6, 15.7 46.7, 14.4 37.3 M13.5 60.9 C13.4 51.6, 13.9 43, 14.3 36.6 M14 36 C14.7 29.7, 18.5 22.4, 27.3 22 M14.8 37.6 C15.5 27.3, 18.8 24.8, 27.6 25.7 M26 24 C26 24, 26 24, 26 24 M26 24 C26 24, 26 24, 26 24"/><text class="sk-t sk-b" x="74" y="55.8" font-size="20" text-anchor="middle">video</text><path class="sk-f1" d="M26 104L122 104Q134 104 134 116L134 142Q134 154 122 154L26 154Q14 154 14 142L14 116Q14 104 26 104Z"/><path class="sk-l1" d="M26.9 105.9 C44.6 102.4, 66.1 103.4, 121.6 105.3 M25.8 103 C62.2 102.9, 96.9 104.5, 122.4 102.9 M122 104 C131.8 102.1, 134 106.7, 134.9 114.5 M121.8 104.4 C128.8 105.2, 132.8 108.7, 135.1 117.4 M134.3 114.1 C132.5 122.8, 133.8 128.9, 132 144 M134.3 116.3 C134.1 122.1, 133.4 126.5, 133 141.9 M134 142 C134.7 148, 128.6 156.1, 120.8 153.7 M135.1 140.5 C135.3 150.3, 129.7 154.1, 121.9 156 M120.6 154.4 C84.9 153.5, 46.5 155.3, 28.2 155.7 M122.6 155 C96.1 154.5, 67.9 154, 26 153.9 M26 154 C20.1 153.9, 16 147.9, 15.5 140.1 M24.3 152.4 C18.9 155.3, 13.9 150.9, 12.6 140.8 M12.6 140.5 C14.1 135.2, 14.8 126.1, 14.8 117.8 M14.2 141.5 C14 134.3, 13.3 127.6, 13.9 115.2 M14 116 C15.1 105.8, 19.6 103.1, 24.6 103.9 M15.2 116.9 C15.4 106.1, 17.1 102.4, 26 103.5 M26 104 C26 104, 26 104, 26 104 M26 104 C26 104, 26 104, 26 104"/><text class="sk-t sk-b" x="74" y="135.8" font-size="20" text-anchor="middle">question</text><path class="sk-f1" d="M186 14L332 14Q344 14 344 26L344 74Q344 86 332 86L186 86Q174 86 174 74L174 26Q174 14 186 14Z"/><path class="sk-l1 sk-hatch" d="M176.8 17.2 C176.8 17.2, 176.8 17.2, 176.8 17.2 M176.8 17.2 C176.8 17.2, 176.8 17.2, 176.8 17.2 M176.2 31 C182.8 26.6, 184.4 22, 188.8 18.9 M177 31.4 C181.6 24.9, 186.2 20.3, 189.6 17.8 M178.9 44.3 C181.5 39.9, 189.4 33.5, 203 17.9 M176.6 45 C182.8 37.1, 190.2 29.4, 201.3 15.9 M176.9 58.8 C187 47.9, 194.9 38.6, 211.7 15.9 M177.3 57.2 C184.2 48.8, 193.5 38.7, 212.3 15.7 M175.7 72.7 C195.9 50, 214.8 29.2, 225.9 15.2 M177.4 70.8 C191 58.2, 203 41.1, 224 16.2 M178.9 85.8 C192.1 69.9, 202.2 56.9, 237.5 17.8 M177.3 83.7 C198 62.4, 219.5 39.5, 236.6 17.3 M191.7 84.4 C209 65.1, 226.2 47.8, 246.3 19.1 M189.4 84.6 C203.8 67.5, 218.7 49.6, 249.3 18.1 M203.9 84 C213.7 68.4, 225.4 53.1, 260.6 15.9 M201.2 84.3 C216.3 67.7, 229.2 53, 261 17.3 M214.5 85.1 C235.4 58.4, 255.3 32.3, 271.4 16.9 M214.9 85.1 C234.3 62.6, 253.6 37.5, 272.2 17.7 M226.9 83.3 C251 58.3, 271.8 35.4, 283 15.9 M227 83.3 C246.2 61.8, 266.1 38.2, 285 16.4 M236.3 85 C261.4 59.4, 283.9 30.7, 297.5 15.1 M237.3 83.2 C257.5 61.7, 276.6 39.6, 295.7 16.7 M249 83 C270.6 62.2, 290 37.9, 309.9 15.3 M250 85.1 C262.3 69.2, 277 51, 308.1 18.1 M262.9 83 C282.1 59.2, 301.8 38, 318 18.2 M261.2 84.9 C280.2 64.7, 296.2 42.8, 319.3 16.5 M275.2 82.4 C292 65, 308.6 42.7, 331.4 16.7 M274.3 84.6 C287.4 68.6, 303.3 52, 332.6 15.9 M285.1 83.6 C308 58.5, 330.7 33.8, 344.6 20.5 M285.2 84.3 C298.7 70.7, 310.9 56.1, 342.1 18.8 M299.7 82.6 C315.8 64.3, 331.2 43.5, 343.2 32.4 M296.9 84.7 C307 72.8, 316.8 62.9, 343.6 32.5 M308.2 85.2 C323.1 73.7, 331.4 59, 342 44.3 M310.5 84.7 C320.7 70.2, 332.7 57.9, 343.6 46.3 M322.8 82.3 C326.8 76, 333.1 71.1, 344.5 59.4 M322.1 83.5 C327.7 75.7, 335.4 69.9, 342.8 60.6 M333.4 84.8 C334.6 80.8, 339.1 79.1, 342.1 72.9 M332.7 84.3 C335.3 82.6, 336.5 80.3, 341.8 73.1"/><path class="sk-l1" d="M184.4 13.6 C213.9 17.7, 244.9 16.6, 329.9 16.1 M186.6 13.6 C216.5 14.4, 248.2 14.7, 331.1 14.6 M332 14 C338.4 15.5, 344.6 19.1, 345.7 26.8 M330.1 13.9 C341.7 13.6, 344.4 15.7, 346 25.9 M344.9 25.2 C341.8 38.2, 344.5 55.8, 343.1 76 M344 26.6 C343.2 41.9, 345 58, 344.7 74.2 M344 74 C344.3 81.2, 342.1 88, 331 85 M344.9 72.7 C344.9 80.5, 339 84.2, 331.2 86.7 M331.9 88.1 C296.2 83.9, 263.7 84, 188.2 84.3 M331.3 87 C282.6 86.1, 231.2 86.1, 186.3 86.2 M186 86 C176.8 86.4, 175.9 81, 173.2 75.5 M186.6 84.5 C179.8 85.7, 175.8 82.5, 175.5 73.2 M174.9 74.8 C175.2 65.2, 174 51.8, 175.6 24.4 M173.4 74.8 C175.2 59.9, 174.3 45.1, 173 27 M174 26 C176 17, 177.2 14.5, 188.2 13.3 M176.1 25.5 C175.1 18.8, 178.8 12.7, 187.9 13.9 M186 14 C186 14, 186 14, 186 14 M186 14 C186 14, 186 14, 186 14"/><text class="sk-t sk-b" x="259" y="44" font-size="20" text-anchor="middle">X-encoder</text><text class="sk-t sk-cq" x="259" y="69.6" font-size="19.5" text-anchor="middle">mostly frozen</text><path class="sk-l1" d="M137.6 47.5 C143.3 49.8, 151.6 50, 169.2 49.3 M137 50 C144.9 49.7, 153 49.4, 169.6 49.3"/><path class="sk-l1" d="M170.1 49.6 C167 50.3, 165.2 52.1, 159 55.2 M169.7 49.1 C167.3 51, 164.3 52.4, 158.9 55.7"/><path class="sk-l1" d="M169.7 49.2 C167.7 47.4, 165.9 47, 159.5 42.7 M169.8 48.8 C166.8 47.3, 163.5 44.9, 159 42.2"/><path class="sk-f2" d="M186 126L332 126Q344 126 344 138L344 186Q344 198 332 198L186 198Q174 198 174 186L174 138Q174 126 186 126Z"/><path class="sk-l2" d="M183.8 125.4 C216.9 124.4, 242.4 128.3, 330.8 125.4 M185.9 126.8 C228.7 128.3, 273.5 128.3, 333 125.5 M332 126 C340.4 125.5, 345.7 131.5, 342.8 139.2 M331.1 125 C342.3 127.5, 342.5 131.8, 342.8 139.9 M346.1 139.6 C342.5 149.9, 343.7 157, 345.4 187.9 M343.6 137.1 C343.5 154, 343.9 169.9, 343.6 186.7 M344 186 C343.5 195.5, 340.3 200, 331.5 200.2 M344.3 185.1 C344.3 193.9, 337.5 197.6, 329.9 195.9 M330.1 199.2 C283.6 197.6, 234.7 198.6, 188.1 198.3 M331.1 198.9 C290.2 199.8, 249.3 198.4, 186.9 198.7 M186 198 C179 199.5, 175.8 195.2, 172.9 185.4 M186.8 196.8 C176.5 199.6, 174.5 193.7, 176.1 185.8 M175.3 187.2 C176.6 172.1, 175.8 162.3, 172.7 138.4 M174.1 184.9 C174.2 169.3, 173 152.8, 173.5 138.1 M174 138 C173.2 131.2, 176.9 125, 186.4 124.1 M173.4 139 C174.5 131.1, 177.1 125.2, 186.6 126.9 M186 126 C186 126, 186 126, 186 126 M186 126 C186 126, 186 126, 186 126"/><text class="sk-t sk-b" x="259" y="156" font-size="20" text-anchor="middle">predictor</text><text class="sk-t sk-cq" x="259" y="181.6" font-size="19.5" text-anchor="middle">8 Llama layers</text><path class="sk-l1" d="M258.9 88.3 C256.9 98, 257.4 100.7, 258.1 124.1 M258.3 90 C258.9 100.5, 257.5 110.1, 257.2 121.2"/><path class="sk-l1" d="M257.9 122.6 C257 120, 255.7 116.9, 251.8 111 M258.2 121.7 C255.8 118.2, 253.6 114.7, 251.2 110.5"/><path class="sk-l1" d="M257.4 122.2 C258.8 119.7, 260.1 117, 264.1 110.3 M258.4 122.2 C260.2 117.9, 262.6 114, 264.8 111.2"/><path class="sk-l1" d="M137.6 131.3 C143.1 134.1, 149.5 137.7, 169.7 151.2 M135.3 131.7 C150.3 138.2, 163 144.8, 170.6 150.6"/><path class="sk-l1" d="M170.1 149.3 C168.2 149.4, 165.3 149.9, 157.4 150.5 M169.9 149.6 C167.5 150, 164.5 150.6, 157.4 150.8"/><path class="sk-l1" d="M169.7 150.5 C168.5 148.2, 166.8 145.3, 162.6 139.6 M170 150.1 C168.4 147.2, 167.2 144.9, 163.1 138.9"/><text class="sk-t sk-c1" x="360" y="44" font-size="20" text-anchor="start">304M</text><text class="sk-t sk-c2" x="174" y="222" font-size="20" text-anchor="start">490M, trained</text><path class="sk-l2 sk-thick" d="M345.8 162.3 C363.8 162.2, 377.1 161.4, 419.3 162.3 M348.4 161.5 C365 161.9, 383.6 161.9, 419.8 161.8"/><path class="sk-l2" d="M420.3 161.7 C417.4 163.1, 416.2 164.6, 409.1 168.2 M420.3 162.3 C417.3 164.2, 414.3 165.8, 409 168.5"/><path class="sk-l2" d="M419.9 161.3 C418 160.2, 415.2 159.5, 409.5 155.7 M419.6 162 C416.8 160.3, 413.5 157.9, 409.1 155"/><circle class="sk-f2" cx="452" cy="162" r="27"/><path class="sk-l2" d="M460.1 137.9 C465.2 138.9, 470.1 143.5, 473 148 C475.9 152.6, 478.2 159.6, 477.4 165 C476.6 170.4, 472.6 176.7, 468.4 180.4 C464.2 184.1, 457.5 187, 452.2 187.1 C447 187.3, 441 184.7, 436.9 181.2 C432.9 177.8, 429.4 171.7, 428 166.4 C426.6 161, 426 153.7, 428.4 149.1 C430.8 144.5, 436.9 140.6, 442.3 138.8 C447.7 137, 457.5 138.2, 461 138.2 C464.4 138.3, 463.2 138.9, 463.2 139.2 M448.5 138.1 C453.5 137, 460.2 136.9, 465 139.5 C469.8 142.2, 475.7 148.8, 477.3 153.9 C479 159, 476.8 165.3, 474.9 170.3 C473 175.2, 470.3 180.7, 466 183.3 C461.6 186, 454.2 186.9, 448.8 186 C443.4 185.1, 437.2 182, 433.6 177.8 C430 173.6, 427.2 166.1, 427.2 160.9 C427.2 155.7, 430.2 151.1, 433.6 146.8 C437.1 142.5, 445.5 137, 447.9 135.2 C450.3 133.4, 448.1 135.3, 448 136"/><text class="sk-t sk-b" x="452" y="168.8" font-size="20" text-anchor="middle">ŝy</text><path class="sk-f3" d="M26 268L122 268Q134 268 134 280L134 306Q134 318 122 318L26 318Q14 318 14 306L14 280Q14 268 26 268Z"/><path class="sk-l3" d="M27.6 268.1 C45.2 270.4, 66.6 270, 122.2 270 M25.8 268.7 C59.1 267.4, 90.3 267.1, 121.4 268.9 M122 268 C129.3 266.3, 134.3 271.4, 132.6 281 M120.6 268.8 C127.8 268.3, 133.7 270, 132.7 278.4 M135.1 279.2 C135.5 286.7, 135.8 294.7, 135.2 307.6 M133.5 281.1 C134.6 286.7, 134.8 292.3, 134.1 306.9 M134 306 C133.6 315.3, 129.8 317.6, 122.9 318.9 M132.8 303.9 C135.1 316.5, 131.2 317.4, 123.8 318.4 M120.7 320 C84.5 317, 45.4 317.1, 28.1 319.3 M120.9 318.8 C96.5 318.2, 70.1 318.1, 25.1 317.9 M26 318 C16.1 320.1, 15.5 314.7, 13.1 304.1 M26.3 317.6 C16.1 316, 14.7 316.5, 16.4 305.1 M13.1 307 C12.8 300.4, 12 293.4, 12.4 281.5 M13.1 305.2 C14.5 296.1, 13.4 288.1, 13.2 280.8 M14 280 C13.4 270.5, 19.3 266, 28.1 269.5 M13.7 282 C12.9 270.2, 18.7 266, 24.3 269.1 M26 268 C26 268, 26 268, 26 268 M26 268 C26 268, 26 268, 26 268"/><text class="sk-t sk-b" x="74" y="299.8" font-size="20" text-anchor="middle">answer</text><path class="sk-f3" d="M186 258L332 258Q344 258 344 270L344 318Q344 330 332 330L186 330Q174 330 174 318L174 270Q174 258 186 258Z"/><path class="sk-l3" d="M186.3 257 C217.1 257.7, 243.8 258.6, 333.5 258.2 M186.1 257.9 C238.3 257.7, 288.9 256.8, 331.9 258.6 M332 258 C342 260.1, 344.6 260.4, 343 272.2 M334.2 258.6 C339.2 260, 341.9 261.1, 343.2 267.7 M345.4 269.8 C343.5 287, 344.5 303.9, 343.5 319.6 M344.5 269 C343.5 288.7, 343.9 306.2, 344.9 318 M344 318 C345.6 325.7, 339.3 331.8, 333 328.4 M342.7 318.2 C342.4 325.1, 338.3 328.5, 330.9 329.7 M333.5 328.5 C300 330.9, 268.7 330.2, 188.1 331.8 M332.5 330.8 C288.5 328.6, 245.1 329.8, 186.3 330 M186 330 C176.7 330.2, 175.5 325.1, 171.9 320 M187.5 329.6 C176.6 332.3, 175.6 328.3, 172.8 319.8 M172.1 315.8 C175.1 307.1, 175.4 300.2, 172.8 272 M173.9 317.9 C174.9 305.1, 174.9 293.3, 175 269.5 M174 270 C173.8 261.1, 175.9 256.7, 185.5 257 M174.2 271.3 C172.8 264.1, 177 258.6, 187.8 256.9 M186 258 C186 258, 186 258, 186 258 M186 258 C186 258, 186 258, 186 258"/><text class="sk-t sk-b" x="259" y="288" font-size="20" text-anchor="middle">Y-encoder</text><text class="sk-t sk-cq" x="259" y="313.6" font-size="19.5" text-anchor="middle">EmbeddingGemma</text><path class="sk-l3" d="M135.1 290.8 C142.1 292.6, 150.6 294.7, 168.4 291.5 M136.5 292.1 C148.7 293.1, 162 293.8, 170.4 293.4"/><path class="sk-l3" d="M169.2 293.4 C168.2 293.8, 164.9 296.3, 158.8 300.1 M170.3 293.2 C165.3 295.5, 160.9 298.2, 159.2 299.7"/><path class="sk-l3" d="M170.3 293 C167.3 292.3, 165.4 291, 159.2 286.1 M169.7 292.9 C167.9 291.4, 165.3 289.7, 158.5 286.2"/><path class="sk-l3 sk-thick" d="M347.7 291.8 C362.9 294.9, 378.1 291.8, 418 294.9 M347.5 294 C365.5 292.4, 382.2 293.4, 419.5 292.5"/><path class="sk-l3" d="M419.4 293.7 C417 294.4, 415 295.1, 408.6 299.8 M420 293.1 C417 294.4, 414.5 296.3, 408.9 299.4"/><path class="sk-l3" d="M420.6 293.3 C417.7 291.3, 415.5 289.7, 409.1 285.7 M420.1 292.8 C416.5 290.8, 413.6 289.6, 409 285.9"/><circle class="sk-f3" cx="452" cy="293" r="27"/><path class="sk-l3" d="M451.5 264.5 C456.7 264.1, 464.1 267.4, 468.3 271.2 C472.6 275, 475.8 281.4, 476.9 287.2 C478 293.1, 477.4 301, 475 306.3 C472.7 311.6, 467.7 316.9, 462.8 319.2 C457.9 321.6, 450.8 322.3, 445.5 320.6 C440.1 318.9, 433.6 314.2, 430.7 309.1 C427.7 304.1, 426.8 296.6, 427.6 290.5 C428.4 284.3, 430.7 276.4, 435.4 272.1 C440.2 267.8, 451.5 265.2, 455.9 264.6 C460.4 264, 462.3 267.6, 462.3 268.3 M465.3 269.6 C470 272.1, 473.9 277.4, 475.6 282.7 C477.4 288.1, 477.9 295.8, 476 301.8 C474.1 307.8, 469.3 315.6, 464.5 318.6 C459.6 321.6, 452 321, 446.7 319.9 C441.5 318.8, 436 316.7, 432.8 312.1 C429.6 307.4, 427.5 298.5, 427.5 292.1 C427.6 285.7, 429.6 277.9, 433.2 273.5 C436.7 269.1, 443.6 266.6, 448.8 265.9 C454 265.2, 462 269, 464.4 269.3 C466.8 269.6, 463.4 267.4, 463.3 267.7"/><text class="sk-t sk-b" x="452" y="299.8" font-size="20" text-anchor="middle">sy</text><path class="sk-lbad" d="M451.1 190.6 C451.8 207.7, 451.6 219.1, 450.9 261.3 M453 192 C451.2 215.5, 451.2 236.9, 451.2 262.7"/><path class="sk-lbad" d="M451.2 262.7 C450.9 260, 449.4 257.3, 445.4 251.5 M451.7 261.7 C449.4 258.3, 447 254.4, 445.2 251"/><path class="sk-lbad" d="M452.3 262.3 C452.8 259.7, 455.5 257.4, 459.3 250.9 M451.9 262.2 C454.7 258, 456.9 253.7, 458.7 250.9"/><path class="sk-lbad" d="M451.7 261.6 C452.8 246.9, 451.9 234, 450.5 190.4 M452 261.8 C452.7 234.8, 451.5 206.3, 452.6 191.8"/><path class="sk-lbad" d="M451.4 191.5 C454 193.5, 454.9 196.5, 458.6 203.5 M452.1 191.6 C453.3 194.4, 455 196.8, 459.1 203"/><path class="sk-lbad" d="M452.6 192.6 C450.4 194.8, 448.6 196.7, 445.7 202.9 M452.3 192.1 C450 194.5, 448.6 197, 445.1 202.9"/><text class="sk-t sk-cbad sk-b" x="468" y="234" font-size="20" text-anchor="start">loss</text><path class="sk-l0 sk-dash" d="M480.3 148.6 C488.2 141.8, 493.3 134.9, 512.1 113.9 M479 147.5 C489.3 138.2, 497.8 130.4, 513.8 111"/><path class="sk-l0" d="M513.7 111.8 C513 114.4, 513.3 117.5, 511 124.7 M513.8 112.3 C513.3 115.2, 512.4 119, 511.3 125"/><path class="sk-l0" d="M513.2 111.4 C511.7 112.2, 508.4 113.9, 501.7 114.9 M513.9 112 C510.1 112.6, 506.8 113.7, 501.7 115.7"/><path class="sk-f0" d="M502 54L578 54Q590 54 590 66L590 94Q590 106 578 106L502 106Q490 106 490 94L490 66Q490 54 502 54Z"/><path class="sk-l0 sk-dash" d="M502.9 55.6 C515.3 51.1, 532.3 55, 580.1 55 M502.1 53.3 C527.2 54.5, 550 54, 576.9 54.4 M578 54 C585.6 51.9, 590.9 57.2, 591.2 66.3 M579 55.1 C584.3 55, 588.8 59.5, 591.8 65.7 M587.8 66.9 C588 75.5, 588 86.7, 588.3 95.2 M589.8 65.8 C590 75.6, 589 87.1, 589.8 95 M590 94 C590.5 100.6, 586.5 105.3, 576.8 105.6 M590.8 93.6 C588.2 103.3, 585.9 103.7, 578.8 104 M579.6 106.2 C560.5 106.9, 543.5 104.5, 504 107.4 M579 106.5 C555.7 104.8, 534.7 106.3, 501.4 106 M502 106 C493.1 104, 491 104, 489.8 96.1 M501.2 106.8 C494.9 105, 492.4 100.8, 487.5 96.2 M488.6 94.3 C489.9 82.9, 488.7 72.2, 490.8 67.7 M491 93.6 C489.3 83.9, 488.8 75.9, 490.3 67 M490 66 C488.1 57.7, 496.1 56, 500.5 54.7 M488.7 64 C491.4 60.2, 494.6 54.1, 502.2 54.5 M502 54 C502 54, 502 54, 502 54 M502 54 C502 54, 502 54, 502 54"/><text class="sk-t sk-b" x="540" y="86.8" font-size="20" text-anchor="middle">decoder</text><text class="sk-t" x="528" y="36" font-size="20" text-anchor="middle">if needed</text><text class="sk-t sk-b" x="300" y="388" font-size="21" text-anchor="middle">training compares two embeddings, no word is written</text></svg><figcaption>The parts of VL-JEPA. Blue is given, orange is guessed, green is the target. The decoder is outside the training loop.</figcaption></figure>

> [!PAPER] Chen et al. (2025), VL-JEPA · §2 · page 3
> [![Figure 2 of the VL-JEPA paper: on the left the X-encoder, predictor and Y-encoder with the loss between two embeddings, on the right three ways to use the model](/img/jepa/papers/g8-vl-jepa-architecture.png)](/img/jepa/papers/g8-vl-jepa-architecture.png)
>
> **What it says:** the model "learns to predict the target embedding" and does not rebuild the answer as text. On the right are three uses of one model: write a text, choose among given labels, and find a video for a text.
>
> **What it means:** two of the three uses need no decoder at all. To classify a video, encode each label once and take the label nearest to $$\hat s_y$$. To search, encode the query and take the nearest video. Only captions and open answers need words.

The encoder is the one from [V-JEPA 2](jepa-v-jepa-2.md). It stays frozen for most of the training. A companion paper on the data, Action100M, says that the last phase trains it too. So part of its skill with motion was learned before this paper began.

## The loss pushes as well as pulls

Most models in this section avoid [collapse](jepa-collapse.md) without negative examples. VL-JEPA does not. It uses **InfoNCE**, the contrastive loss of CLIP. The page [push apart or balance](jepa-push-apart-or-balance.md) explains it from the start. Here we need only its form for videos and answers.

A batch has $$N$$ pairs. Let $$S_{ij}$$ be the cosine similarity between the guess for video $$i$$ and the true answer $$j$$. The right pairs are on the diagonal. The loss asks two questions: which answer belongs to this video, and which video belongs to this answer?

$$
\mathcal L=-\frac{1}{2N}\sum_{i=1}^{N}\left[\log\frac{e^{S_{ii}/\tau}}{\sum_j e^{S_{ij}/\tau}}+\log\frac{e^{S_{ii}/\tau}}{\sum_j e^{S_{ji}/\tau}}\right]
$$

The first fraction is the share of the right answer among all answers in the batch. The second is the share of the right video among all videos. The temperature $$\tau$$ sets how hard the loss looks at near misses. The loss is small when the diagonal stands out in its row and in its column.

**By hand.** Two videos, two answers, $$\tau=0.5$$:

| | answer 1 | answer 2 |
|---|---|---|
| video 1 | 0.9 | 0.1 |
| video 2 | 0.2 | 0.8 |

For video 1, divide by 0.5 and take exponentials: $$e^{1.8}=6.05$$ and $$e^{0.2}=1.22$$. The right share is $$6.05/7.27=0.832$$, and $$-\log 0.832=0.184$$. Video 2 gives 0.263. 

Each column gives 0.220. The mean of all four is **0.222**. If all embeddings were the same vector, each share would be one half and the loss would be $$\log 2=0.693$$. If only the guesses were all the same, it could not be lower than that. So collapse is expensive here, and this is why the loss needs no slow copy.

The price is a wrong push now and then. Two videos in one batch can both have the answer "yes", and the loss still treats each as wrong for the other.

Does the pushing help? The authors compared four losses in short runs of 10,000 steps. The text encoder was frozen in all four, so none of them could collapse:

| Loss | Classification | Retrieval | Visual questions |
|---|---|---|---|
| InfoNCE | **23.3** | **30.3** | 44.3 |
| cosine | 16.5 | 20.2 | **46.6** |
| L1 | 14.8 | 15.5 | 41.9 |
| L2 | 13.5 | 11.7 | 43.7 |

InfoNCE is best for naming and searching, and the plain cosine loss is best for questions. The paper adds that only InfoNCE contains an anti-collapse part. With the others, the Y-encoder has to stay frozen. The authors leave [VICReg](jepa-vicreg.md) and [SIGReg](jepa-sigreg.md) "to future works".

## Training in two stages

In the first stage the model sees pairs of pictures or videos with captions, without a real question. Action100M gives the schedule:

| Phase | Batch | Steps | Samples |
|---|---|---|---|
| pictures | 24,576 | 100,000 | 2.46B |
| clips of 8 frames | 12,288 | 60,000 | 0.74B |
| clips of 32 frames, encoder trained too | 12,288 | 10,000 | 0.12B |

Together that is 3.3 billion samples. After the picture phase the model has 61.6% on ImageNet, without training on that test. The authors report four weeks on 24 machines with 8 GPUs each.

The result is called VL-JEPA BASE. In the second stage it trains on questions with answers, on captions and on class labels. This gives VL-JEPA SFT. The difference matters for a fair comparison: SFT has seen data close to some of the tests.

## Write only when the meaning changes

Think of a model that describes a long video. The simple way is to write at a fixed rhythm, say once each second. Most captions then repeat the last one, and writing is the expensive step.

VL-JEPA produces a stream of embeddings, one for each moment. They can be compared without any words. While nothing changes, the embeddings stay in one place. When the action changes, they jump. **Selective decoding** uses this. You choose the number of captions, it cuts the stream into that many pieces, and it writes one caption for the middle of each piece.

This needs the whole recording. For a live stream, such as smart glasses, the paper proposes to write when the embeddings of the last moments spread out too much. It does not test that version.

To find the pieces, start with every second as its own piece. Then join neighbours again and again. Always join the pair that adds the least spread (Ward's rule). For two neighbouring pieces with $$n$$ and $$m$$ seconds and mean embeddings $$a$$ and $$b$$, the added spread is

$$
\Delta=\frac{n\,m}{n+m}\,\lVert a-b\rVert^2
$$

It is small when the pieces mean the same, or when one piece is very short. Example: two pieces of 2 seconds at distance 1 cost $$\frac{4}{4}\cdot1=1$$. Two pieces of 20 seconds at the same distance cost $$\frac{400}{40}\cdot1=10$$. So long pieces with different meanings stay apart.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g8_stream"></div><figcaption>Each bead is one second of an invented video. A fixed clock gives the long scene two captions and the short scenes none. Six cuts by meaning give each of the six scenes one caption.</figcaption></figure>

We tested the cutting on invented videos of 360 seconds with 40 scenes of very different length. No words are written. We count the scenes in which at least one chosen moment falls:

```python
def segments(z, k):
    """Join neighbours until k pieces are left. Always join the pair that adds the least variance (Ward)."""
    parts = [(i, i + 1, z[i], 1) for i in range(len(z))]
    cost = lambda a, b: a[3] * b[3] / (a[3] + b[3]) * ((a[2] - b[2]) ** 2).sum()
    while len(parts) > k:
        i = min(range(len(parts) - 1), key=lambda j: cost(parts[j], parts[j + 1]))
        a, b = parts[i], parts[i + 1]
        parts[i:i + 2] = [(a[0], b[1], (a[2] * a[3] + b[2] * b[3]) / (a[3] + b[3]), a[3] + b[3])]
    return parts
```

```
decodes | scenes that got a caption: fixed clock | pick by meaning
     20 |                                    42% |             50%
     40 |                                    65% |            100%
     60 |                                    77% |            100%
     90 |                                    90% |            100%
    126 |                                   100% |            100%
```

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="Share of 40 scenes in which at least one chosen moment falls, against the number of moments. Picking by meaning finds all scenes with 40. A fixed clock has 90 percent at 90 and all at 126."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="280.0" x2="550" y2="280.0"/><text class="t-tick" x="56.0" y="284.0" text-anchor="end">0</text><line class="grid" x1="64" y1="217.5" x2="550" y2="217.5"/><text class="t-tick" x="56.0" y="221.5" text-anchor="end">25</text><line class="grid" x1="64" y1="155.0" x2="550" y2="155.0"/><text class="t-tick" x="56.0" y="159.0" text-anchor="end">50</text><line class="grid" x1="64" y1="92.5" x2="550" y2="92.5"/><text class="t-tick" x="56.0" y="96.5" text-anchor="end">75</text><line class="grid" x1="64" y1="30.0" x2="550" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">100</text><text class="t-tick" x="64.0" y="300.0" text-anchor="middle">20</text><text class="t-tick" x="155.7" y="300.0" text-anchor="middle">40</text><text class="t-tick" x="247.4" y="300.0" text-anchor="middle">60</text><text class="t-tick" x="384.9" y="300.0" text-anchor="middle">90</text><text class="t-tick" x="550.0" y="300.0" text-anchor="middle">126</text><line class="axis" x1="64" y1="280" x2="550" y2="280"/><polyline class="l2" points="64.0,155.0 155.7,30.0 247.4,30.0 384.9,30.0 550.0,30.0"/><g class="mark"><title>by meaning, 20: 50</title><circle class="s2 ring" cx="64.0" cy="155.0" r="5"/></g><g class="mark"><title>by meaning, 40: 100</title><circle class="s2 ring" cx="155.7" cy="30.0" r="5"/></g><g class="mark"><title>by meaning, 60: 100</title><circle class="s2 ring" cx="247.4" cy="30.0" r="5"/></g><g class="mark"><title>by meaning, 90: 100</title><circle class="s2 ring" cx="384.9" cy="30.0" r="5"/></g><g class="mark"><title>by meaning, 126: 100</title><circle class="s2 ring" cx="550.0" cy="30.0" r="5"/></g><polyline class="l1" points="64.0,175.0 155.7,117.5 247.4,87.5 384.9,55.0 550.0,30.0"/><g class="mark"><title>fixed clock, 20: 42</title><circle class="s1 ring" cx="64.0" cy="175.0" r="5"/></g><g class="mark"><title>fixed clock, 40: 65</title><circle class="s1 ring" cx="155.7" cy="117.5" r="5"/></g><g class="mark"><title>fixed clock, 60: 77</title><circle class="s1 ring" cx="247.4" cy="87.5" r="5"/></g><g class="mark"><title>fixed clock, 90: 90</title><circle class="s1 ring" cx="384.9" cy="55.0" r="5"/></g><g class="mark"><title>fixed clock, 126: 100</title><circle class="s1 ring" cx="550.0" cy="30.0" r="5"/></g><line class="grid" x1="556.0" y1="30.0" x2="566.0" y2="30.0"/><rect class="s2" x="570.0" y="25.0" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="34.0" text-anchor="start">by meaning: 100</text><line class="grid" x1="556.0" y1="30.0" x2="566.0" y2="47.0"/><rect class="s1" x="570.0" y="42.0" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="51.0" text-anchor="start">fixed clock: 100</text><text class="t-tick" x="307.0" y="320.0" text-anchor="middle">moments chosen in a video of 360 seconds</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">scenes that were hit, %</text></svg><figcaption>Our test, the mean of 20 invented videos. With 40 captions, picking by meaning finds every scene, and the clock finds 65% of them. Our scenes have sharp borders, so real videos are harder.</figcaption></figure>

The paper tested it on 218 real videos of about 6 minutes, with about 143 notes by people for each. Each note is compared with the caption that is nearest in time. The score is CIDEr, which counts shared words and gives rare words more weight.

> [!PAPER] Chen et al. (2025), VL-JEPA · §4.6 · page 8
> [![Figure 4 of the VL-JEPA paper: captions written at chosen points of an embedding stream, and a chart in which selective decoding keeps a higher score than uniform decoding](/img/jepa/papers/g8-vl-jepa-selective.png)](/img/jepa/papers/g8-vl-jepa-selective.png)
>
> **What it says:** one caption per 2.85 seconds on average, chosen by meaning, scores the same as one caption each second on a fixed clock.
>
> **What it means:** for 6 minutes that is 126 captions and not 360. The saving is in the number of captions. The video encoder still has to look at every moment, so the whole system is not 2.85 times faster.

## Where it wins

Table 1 of the paper compares models that were not trained on the tests. Scores are in percent: the first guess is right, or the right video comes first.

| Model | Samples seen | Classification, average of 8 | Retrieval, average of 8 |
|---|---|---|---|
| CLIP ViT-L | 12.8B | 30.7 | 35.3 |
| SigLIP2 ViT-g | 40B | 39.8 | 47.5 |
| PE-Core ViT-G | 86B | 44.7 | 58.1 |
| **VL-JEPA BASE** | 3.3B | **52.5** | **63.7** |

The gain comes from motion. On Something-Something v2, where the label depends on movement, BASE has 19.3 and PE-Core 9.0. On Kinetics-400, where one frame often tells the answer, PE-Core leads with 76.4 to 64.8. So the average hides two opposite results. The authors explain the second one by the number of captions seen, which is far smaller for VL-JEPA.

The cleanest test is another one. The authors trained a text-writing model and a special VL-JEPA on the same data. Both use the same frozen encoder, here the Perception Encoder and not V-JEPA 2. This VL-JEPA trains 0.5 billion parameters, and its rival trains 1 billion.

After 15 million samples the text gives a caption score of 14.8 against 7.1. The figure on the same page shows about 19 against 9. We cannot say which is right, but both put VL-JEPA at about twice the score. When both must write text, they take about the same time.

## Where it does not

For questions about pictures, VL-JEPA ranks a list of given answers. SFT is near older text models and below some newer ones:

| Test | VL-JEPA SFT, 1.6B | A stronger rival |
|---|---|---|
| GQA, relations in a picture | 61.5 | InternVL-Chat-13B 66.6 |
| TallyQA, counting | 69.9 | PaliGemma-3B 76.8 |
| POPE, does it invent objects? | 85.7 | SmolVLM-2B 87.5 |
| POPEv2 | 86.3 | Qwen2-VL-2B 91.3 |

Specialists also beat it on their own ground: 92.1 against 84.8 on Kinetics-400. On the WorldPrediction test, which asks for the action between two pictures, SFT has 65.7. The best rival in the table, Qwen2.5-VL-72B, has 57.0. That is a choice among given answers, the kind of task this design is made for.

The limits follow from the design:

1. **Longer thinking is not tested.** The paper states its aim is "not to propose a universal alternative to VLMs". It leaves reasoning, the use of tools and acting as an agent to models that write tokens.
2. **The decoder is hardly described.** We found neither its size nor a full account of its training.
3. **All results come from the authors.** By January 2027 we found no official weights open to the public, and no repetition at full size.
4. **One meaning per answer.** An embedding of a long answer with several steps must hold all of them in 1,536 numbers. The paper does not test this.

## What is JEPA about it?

If it is contrastive and has a text encoder, is it just CLIP? The answer is in the question. CLIP has no predictor: it compares a picture with a text. VL-JEPA predicts the answer from a picture **and** a question, so the same video gives different embeddings for different questions. That middle part, $$\hat s_y=g_\phi(s_x,\text{question})$$, makes it a joint-embedding *predictive* architecture. Here $$s_x$$ is the embedding of the video alone, and $$g_\phi$$ takes the question as a second input.

It also shows a limit of the slogan "JEPA is not contrastive". Here the contrastive loss was the best choice, and the paper says it was picked for its "maturity" in this field.

## Summary

- VL-JEPA predicts the embedding of the answer and not its words. Different sentences with one meaning should lie close together, and often they do.
- It has a V-JEPA 2 encoder (304M, frozen until the last phase), a trained predictor (490M) and a text encoder. The decoder stays outside the main training.
- The loss is InfoNCE in both directions. In the worked example it is 0.222.
- Selective decoding cuts a recording where the meaning changes and writes one caption per piece. The authors report 2.85 times fewer captions for the same score.
- It leads on motion and search, and trails on counting, on picture questions and on labels that one frame gives away.
- All numbers are the authors' own. We found no official weights open to the public.

Here the answers to one question meant nearly the same. In running text the next words often do not, and then the average is no answer.

## References

1. Chen et al. (2025). [VL-JEPA: Joint Embedding Predictive Architecture for Vision-language](https://arxiv.org/abs/2512.10942). Version 2.
2. Assran et al. (2025). [V-JEPA 2](https://arxiv.org/abs/2506.09985).
3. Chen et al. (2026). [Action100M: A Large-scale Video Action Dataset](https://arxiv.org/abs/2601.10592). January 2026, the training schedule.
4. Radford et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020). CLIP.
