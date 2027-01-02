---
title: "JEPA for Text: Why It Is Hard"
description: "A hidden word is often a real choice, so its average meaning is no word. Four attempts at JEPA for text, and a small lesson on gains that were only luck."
date: 2027-01-02
tags: [jepa, nlp, maths]
series: "JEPA, From the Ground Up"
motif: waves
accent: "#4fd1a1"
series_part: 30
---
"The soup is ___." Is it hot or cold? You cannot know, and there is no word in the middle that is half right.

In 2026 two researchers trained the same kind of JEPA on pictures and on sentences. On pictures its embeddings stayed rich. On sentences they shrank until nothing could be read from them: 50.02% on film reviews, where the only answers are good and bad. BERT, trained on the same sentences to name the hidden word, reached 81.91%.

> [!TIP] The whole idea in one minute
> A JEPA that is trained with a squared error learns the **average** of all possible targets. For a hidden patch of a photo, the possible targets are alike, and their average is a good patch. For a hidden word they can be opposites, and their average means nothing. So the JEPAs for text that work add something. It is the usual loss on the next word, two views of one meaning, or a strict rule against [collapse](jepa-collapse.md). Some reported gains rest on few random seeds, and when 22 ideas are tried, the best one often looks good by luck alone.

## The average of two words is no word

Give each target one number. A hidden patch of fur is a little darker or a little lighter: 0.9 or 1.1, equally likely. A hidden word is *hot* or *cold*: +1 or −1, equally likely. Which single guess has the smallest mean squared error?

- **The patch.** The best guess is 1.0. The error is $$0.1^2=0.01$$. The guess is a normal patch of fur.
- **The word.** The best guess is 0. The error is $$1^2=1$$. The guess is a place where no word lives.

<figure class="fig sketch"><svg viewBox="0 0 600 372" role="img" aria-label="A hidden patch can have the values 0.9 or 1.1, and the average 1.0 is a good answer. A hidden word can be hot, plus one, or cold, minus one, and the average 0 is no word."><path class="sk-l0" d="M39.1 119.4 C144.8 121.7, 248.1 121.5, 559.3 119.4 M39.8 119.9 C221.3 122.6, 403.7 122.6, 560 119.7"/><text class="sk-t sk-b" x="20" y="38" font-size="20" text-anchor="start">a hidden patch of fur</text><circle class="sk-f3" cx="471" cy="120" r="12"/><path class="sk-l3" d="M477 109.2 C479.1 110.3, 480.3 113.6, 481.2 115.8 C482.2 118.1, 483.2 120.3, 482.6 122.7 C482 125, 480 128.4, 477.7 130.1 C475.4 131.7, 471.2 133.1, 468.7 132.7 C466.1 132.4, 463.5 130, 462.2 128 C460.9 126.1, 460.9 123.5, 460.7 121 C460.5 118.6, 459.7 115.1, 460.9 113.1 C462 111.1, 464.9 109.3, 467.7 109 C470.5 108.6, 475.8 110.3, 477.8 111 C479.8 111.8, 479.8 113.5, 479.8 113.7 M473.7 108.8 C475.9 109.4, 477.9 112.3, 479.6 114.5 C481.3 116.6, 484.2 119.6, 483.8 121.8 C483.4 124.1, 479.2 126.1, 477.2 127.8 C475.2 129.4, 474 131.9, 471.9 131.9 C469.8 132, 466.2 129.9, 464.5 128.2 C462.7 126.4, 462 123.9, 461.4 121.3 C460.9 118.7, 460.3 114.9, 461.2 112.9 C462.1 110.8, 464.9 109.8, 467.1 109.1 C469.3 108.5, 473.5 109.3, 474.5 108.9 C475.6 108.6, 473.7 107, 473.4 107"/><circle class="sk-f3" cx="509" cy="120" r="12"/><path class="sk-l3" d="M510.5 108.1 C512.8 108.5, 516.4 109.9, 518.2 111.9 C520 113.9, 521.5 117.4, 521.4 120.1 C521.2 122.8, 519.2 126.2, 517.5 128.2 C515.8 130.2, 513.8 131.6, 511.3 132.1 C508.8 132.7, 504.6 132.7, 502.5 131.5 C500.4 130.3, 499.1 127.5, 498.5 124.9 C498 122.4, 498.4 118.9, 499.2 116.3 C500 113.7, 500.9 110.6, 503.3 109.3 C505.7 108, 511.7 108.5, 513.6 108.4 C515.6 108.3, 515.2 108.4, 515 108.7 M512 108.9 C514.4 109.6, 517.1 111.2, 518.6 113.1 C520 114.9, 520.9 117.5, 520.6 120 C520.4 122.5, 518.6 126.2, 516.9 128 C515.3 129.8, 512.9 130.1, 510.8 130.7 C508.7 131.3, 506.1 132.3, 504.3 131.5 C502.5 130.7, 501.3 128.2, 500 125.8 C498.7 123.4, 496.4 119.8, 496.6 117.2 C496.9 114.6, 499.1 111.7, 501.6 110.2 C504.1 108.7, 510.2 108.3, 511.7 108.2 C513.3 108.1, 511.1 109.5, 510.9 109.4"/><circle class="sk-f2" cx="490" cy="120" r="8"/><path class="sk-l2" d="M489.5 112.1 C490.9 111.9, 492.1 113.1, 493.2 114.2 C494.3 115.3, 495.8 116.9, 496.3 118.5 C496.8 120.2, 496.7 122.6, 496.1 124 C495.6 125.4, 494.4 126.2, 492.9 126.8 C491.4 127.5, 488.8 128.4, 487.2 127.9 C485.6 127.4, 483.9 125.2, 483.2 124 C482.6 122.7, 482.7 122, 483 120.2 C483.3 118.4, 483.8 114.8, 485 113.4 C486.2 112, 489.5 112.4, 490.4 112 C491.4 111.6, 490.8 110.7, 490.7 110.9 M490 110.2 C491.4 109.8, 493.6 110.4, 494.7 111.9 C495.7 113.3, 496.2 117.2, 496.5 119 C496.7 120.8, 496.9 121.2, 496.1 122.8 C495.2 124.4, 492.5 127.8, 491.2 128.6 C490 129.3, 489.6 127.9, 488.5 127.2 C487.5 126.6, 486 126.1, 485 124.8 C484 123.4, 482.4 120.7, 482.4 119 C482.4 117.3, 484 115.9, 485 114.7 C486.1 113.6, 487.6 112.3, 488.7 112 C489.7 111.7, 491.1 112.7, 491.4 112.8"/><text class="sk-t sk-c3" x="463" y="154" font-size="20" text-anchor="middle">0.9</text><text class="sk-t sk-c3" x="517" y="154" font-size="20" text-anchor="middle">1.1</text><text class="sk-t sk-c2 sk-b" x="490" y="92" font-size="20" text-anchor="middle">guess 1.0</text><text class="sk-t" x="370" y="102" font-size="20" text-anchor="middle">error 0.01</text><path class="sk-l0" d="M40.6 275.4 C144.2 275.7, 248.9 275.8, 559.7 276.1 M40.4 276.4 C162.5 274.4, 284.7 274.2, 559.8 276.1"/><text class="sk-t sk-b" x="20" y="194" font-size="20" text-anchor="start">a hidden word: "the soup is ..."</text><circle class="sk-f3" cx="490" cy="276" r="12"/><path class="sk-l3" d="M494.3 266.4 C496.7 267.1, 499.5 268.3, 500.5 270.4 C501.5 272.6, 501.1 276.8, 500.5 279.2 C499.9 281.5, 498.6 283, 496.8 284.4 C494.9 285.8, 491.6 287.7, 489.3 287.6 C487 287.6, 484.6 285.9, 482.9 284.1 C481.1 282.4, 479 279.7, 478.6 277.1 C478.3 274.5, 479.4 270.6, 480.7 268.5 C482 266.5, 483.8 265, 486.4 264.7 C489 264.5, 494.7 266.5, 496.4 267 C498.2 267.6, 497.1 268.1, 496.9 268 M487.3 265.2 C489.6 264.3, 492.6 263.3, 494.7 264.3 C496.7 265.3, 498.5 269.2, 499.6 271.3 C500.7 273.4, 501.9 274.7, 501.5 276.7 C501.1 278.7, 498.9 281.5, 497.2 283.3 C495.5 285.2, 493.7 287.5, 491.6 287.6 C489.4 287.6, 486.5 285.5, 484.3 283.7 C482.1 281.9, 479.1 278.7, 478.4 276.8 C477.7 274.8, 478.4 273.8, 479.8 271.9 C481.3 270, 485.8 266.4, 487 265.4 C488.1 264.4, 487.1 265.5, 487 265.8"/><circle class="sk-f3" cx="110" cy="276" r="12"/><path class="sk-l3" d="M112 265.5 C114.5 265.8, 117.9 267.5, 119.4 269 C120.9 270.5, 121.2 272.3, 121.1 274.6 C120.9 276.9, 120 280.6, 118.5 282.6 C116.9 284.7, 113.9 286.5, 111.7 286.9 C109.5 287.3, 107.4 286.2, 105.2 285.1 C103.1 284.1, 99.6 283, 98.5 280.7 C97.5 278.5, 98.1 273.8, 99 271.6 C99.9 269.3, 101.7 268.3, 104 267.3 C106.4 266.3, 111.5 265.9, 113.1 265.7 C114.7 265.4, 113.7 265.8, 113.5 265.7 M104.4 266.6 C106.2 265.2, 109.6 263.5, 111.7 264 C113.8 264.6, 115.5 267.8, 117.2 269.9 C119 272, 122 274.1, 122.1 276.5 C122.1 278.9, 119.5 282.7, 117.6 284.3 C115.6 285.9, 112.4 285.8, 110.4 286.3 C108.5 286.8, 107.5 288.2, 105.8 287.4 C104.1 286.5, 101.2 283.9, 100.4 281.1 C99.5 278.3, 100.1 273.1, 100.6 270.6 C101 268, 102.5 266.7, 103 266 C103.4 265.2, 102.8 266, 103.4 266.1"/><circle class="sk-f2" cx="300" cy="276" r="10"/><path class="sk-l2" d="M297.7 267.4 C299.3 267.1, 302.5 266.6, 304.4 267.5 C306.3 268.4, 308.4 270.8, 309 272.8 C309.5 274.8, 308.3 277.7, 307.7 279.5 C307.1 281.3, 306.7 282.6, 305.2 283.6 C303.7 284.6, 300.5 285.8, 298.5 285.7 C296.4 285.6, 294.4 284.7, 293 282.9 C291.6 281.1, 290 277.2, 290 275.1 C290.1 272.9, 292.1 271.1, 293.6 269.7 C295 268.4, 297.7 267.8, 298.8 267.2 C299.9 266.6, 300.2 266.2, 300.2 266.1 M302.7 268.3 C304.1 268.8, 305.9 269.4, 307.1 271.3 C308.2 273.2, 309.9 277.9, 309.8 279.8 C309.8 281.7, 308.4 281.7, 306.9 282.7 C305.3 283.7, 303.1 285.3, 300.6 285.5 C298.2 285.8, 293.6 285.4, 292.2 284.1 C290.8 282.8, 292.2 279.9, 292 277.8 C291.9 275.6, 290.5 273.1, 291.3 271.1 C292 269, 294.6 266.2, 296.7 265.5 C298.7 264.8, 302.2 266.7, 303.5 266.9 C304.7 267.1, 304 266.3, 303.9 266.7"/><text class="sk-t sk-c3" x="490" y="312" font-size="20" text-anchor="middle">hot, +1</text><text class="sk-t sk-c3" x="110" y="312" font-size="20" text-anchor="middle">cold, −1</text><text class="sk-t sk-c2 sk-b" x="300" y="248" font-size="20" text-anchor="middle">guess 0</text><text class="sk-t sk-cbad" x="300" y="312" font-size="20" text-anchor="middle">error 1, and no word</text><text class="sk-t sk-b" x="300" y="354" font-size="21" text-anchor="middle">the average of two patches is a patch</text></svg><figcaption>The same rule, two results. The best guess under a squared error is the average. Between two patches of fur there is fur. Between hot and cold there is no word.</figcaption></figure>

We chose these numbers to show the idea. How far apart the targets really are depends on the encoder, and the next section looks at a measurement.

The averaging itself follows from the loss, and a larger network cannot escape it. Let $$s_x$$ be the embedding of what the model sees and $$s_y$$ the embedding of what is hidden. The predictor $$g_\phi$$ gives the guess $$\hat s_y=g_\phi(s_x)$$. For a fixed encoder, the average loss splits into two parts:

$$
\mathbb E\,\lVert g_\phi(s_x)-s_y\rVert^2=\underbrace{\mathbb E\,\lVert g_\phi(s_x)-\mathbb E[s_y\mid s_x]\rVert^2}_{\text{can be learned away}}+\underbrace{\mathbb E\,\operatorname{Var}(s_y\mid s_x)}_{\text{stays}}
$$

$$\mathbb E[s_y\mid s_x]$$ is the average target for this context. The first part is the squared distance from the guess to that average. The best predictor makes it zero. The second part is how widely the targets spread around it. For the patch the second part is 0.01, and for the word it is 1. The proof is the one in [why not pixels](jepa-why-not-pixels.md), with embeddings in place of pixels.

Here comes the danger. In a JEPA the target embedding is learned too. The second part can also shrink in another way: the encoder moves *hot* and *cold* to the same point. Then the loss is small, and the model can no longer tell them apart. So **the wider the possible targets are spread, the more the loss can gain by forgetting the difference.**

That does not prove that training goes there, but the pull exists. In text, the difference is often the whole message.

A normal language model does not have this problem. It gives a probability to each word: 50% hot, 50% cold. That answer is exact, and it keeps the two apart. This is the strongest argument for tokens, and it is a fair one.

## The same test on pictures and on sentences

Dinh and Vo named it "the JEPA paradox in language" in July 2026 and measured it. They trained an I-JEPA on 100,000 images and a text version, T-JEPA, on 100,000 sentences. Both had encoders of similar size and 15 passes over the data.

> [!PAPER] Dinh and Vo (July 2026, preprint) · Figure 1 · page 2
> [![Figure 1 of the paper: a cat photo with a hidden patch and four similar fillings, beside the sentence The cat blank on the mat with many different possible words](/img/jepa/papers/g8-text-paradox.png)](/img/jepa/papers/g8-text-paradox.png)
>
> **What it says:** masked patches have "a low-variance conditional distribution". Masked text leaves many valid words in different directions, and a squared error pulls the guess to their centre.
>
> **What it means:** the four fillings of the cat are all fur. The fillings of the sentence are *sat*, *lay*, *was*, *slept*. Their centre is a word that nobody wrote.

Their numbers fit the story. Halfway through the training, the estimated spread of the targets was 0.0149 for text and 0.0062 for images. The two estimates are made in different ways, so read them as a hint. The **effective rank**, the number of directions that the embeddings really use, fell from 4.66 to 1.57 for text. For images it rose and settled near 4.7 to 4.85. Five more text runs failed in the same way.

For a second test they trained on 3 million sentences and froze the models:

| Test | BERT, names the word | T-JEPA | Pure guessing |
|---|---|---|---|
| IMDB, film reviews | 81.91 | 50.02 | 50 |
| SNLI, does B follow from A? | 59.72 | 33.34 | 33.3 |

Two limits. It is one recipe and one size, and the collapse guard was only the [slow copy](jepa-the-slow-teacher.md). A stronger anti-collapse term might have saved the rank. An older result points the other way. **data2vec** (Meta, 2022) hid words and predicted the slow copy's embeddings, with no loss on words. Its target was the average of several layers, each one normalised. On the GLUE tests it had 82.7, and its BERT-type rival had 82.5.

So the recipe matters. What the 2026 paper shows is that the recipe for images cannot be copied to text as it is.

## First way out: two views of one meaning

If one hidden word is a free choice, hide something that is not. A request in words and the code that answers it have nearly one meaning: "lines that start with a digit" and `^[0-9].*`. Given the first, much of the second is known.

**LLM-JEPA** (Huang, LeCun and Balestriero, September 2025) uses such pairs to fine-tune a language model:

$$
\mathcal L=\mathcal L_{\text{next word}}+\lambda\; D\big(\hat s_y,\;s_y\big),\qquad D=1-\cos
$$

Here $$s_x$$ is the embedding of the request, taken from the last layer at its last token. $$s_y$$ is the embedding of the code, made by the same model. The predictor is not a new network: a few special tokens, [PRED], are added after the request, and the model itself turns them into $$\hat s_y$$. A mask stops the code from reading the request. With zero tokens the guess is simply $$s_x$$, and some of the best cells use that. $$\lambda$$ is the weight of the second term, and the authors try 0.5, 1, 2 and 4.

<figure class="fig sketch"><svg viewBox="0 0 600 320" role="img" aria-label="LLM-JEPA. One language model reads a request in words and, separately, the code that answers it. Extra predictor tokens turn the embedding of the text into a guess for the embedding of the code."><path class="sk-f1" d="M26 30L192 30Q204 30 204 42L204 74Q204 86 192 86L26 86Q14 86 14 74L14 42Q14 30 26 30Z"/><path class="sk-l1" d="M23.8 28.6 C61.1 31.4, 92.5 31.2, 190.3 28.6 M25.4 29.8 C83 31.8, 142.7 31.8, 191.9 29.2 M192 30 C199.1 28.6, 203.7 33.7, 204.5 43.7 M192.7 30.6 C202.4 29.5, 204.5 33.7, 204.7 44.2 M204 43.9 C204.6 53.7, 205.2 61.9, 203.6 76 M203.3 42.1 C203 51.1, 204.3 58.4, 204.4 74.9 M204 74 C202.6 81.7, 199.1 85.9, 190.7 88.2 M205.3 74.6 C202.9 80.7, 197.5 87, 189.7 83.7 M192.2 85.5 C132.4 88.1, 69.2 86.3, 28.2 87.3 M191 87 C152.2 85.3, 111.2 85.7, 27 85.8 M26 86 C19.6 87.8, 16 81.5, 12.3 72.6 M27.5 84.3 C18.5 88.1, 13 83.1, 16.3 75.2 M13.6 75.7 C16.1 61.6, 15.7 54.7, 14.4 43.3 M13.5 72.9 C13.4 61.4, 13.9 50.6, 14.3 42.6 M14 42 C14.7 35.7, 18.5 28.4, 27.3 28 M14.8 43.6 C15.5 33.3, 18.8 30.8, 27.6 31.7 M26 30 C26 30, 26 30, 26 30 M26 30 C26 30, 26 30, 26 30"/><text class="sk-t sk-b" x="109" y="52" font-size="20" text-anchor="middle">the request</text><text class="sk-t sk-cq" x="109" y="77.6" font-size="19.5" text-anchor="middle">in words</text><path class="sk-f3" d="M26 214L192 214Q204 214 204 226L204 258Q204 270 192 270L26 270Q14 270 14 258L14 226Q14 214 26 214Z"/><path class="sk-l3" d="M26.9 215.9 C58.6 211.9, 94.1 212.8, 191.6 215.3 M25.8 213 C88.1 212.5, 148.8 214.1, 192.4 212.9 M192 214 C201.8 212.1, 204 216.7, 204.9 224.5 M191.8 214.4 C198.8 215.2, 202.8 218.7, 205.1 227.4 M204.3 224.1 C202.5 234.2, 203.9 241.8, 202 260 M204.3 226.3 C204.1 233.5, 203.4 239.1, 203 257.9 M204 258 C204.7 264, 198.6 272.1, 190.8 269.7 M205.1 256.5 C205.3 266.3, 199.7 270.1, 191.9 272 M190.6 270.4 C127.7 269.2, 62.1 271, 28.2 271.7 M192.6 271 C146.7 270.3, 99.2 269.8, 26 269.9 M26 270 C20.1 269.9, 16 263.9, 15.5 256.1 M24.3 268.4 C18.9 271.3, 13.9 266.9, 12.6 256.8 M12.6 256.5 C14 249.5, 14.8 238.6, 14.8 227.8 M14.2 257.5 C14 248.6, 13.3 240.2, 13.9 225.2 M14 226 C15.1 215.8, 19.6 213.1, 24.6 213.9 M15.2 226.9 C15.4 216.1, 17.1 212.4, 26 213.5 M26 214 C26 214, 26 214, 26 214 M26 214 C26 214, 26 214, 26 214"/><text class="sk-t sk-b" x="109" y="236" font-size="20" text-anchor="middle">the code</text><text class="sk-t sk-cq" x="109" y="261.6" font-size="19.5" text-anchor="middle">that answers it</text><path class="sk-f0" d="M258 30L354 30Q366 30 366 42L366 258Q366 270 354 270L258 270Q246 270 246 258L246 42Q246 30 258 30Z"/><path class="sk-l0" d="M257.7 30.7 C278.4 28.5, 295.3 30.7, 354.9 29.5 M258.2 30.4 C295.6 29.4, 334.2 30.4, 354.9 30.9 M354 30 C362.1 32, 366.3 36.1, 367.3 41.7 M353 30.1 C362.2 27.9, 368.1 35.7, 367.6 42.7 M366.5 40.8 C368.5 120.8, 366.4 201.7, 366.7 259.7 M365.2 42.4 C364.3 123, 363.8 204.3, 365.9 257.1 M366 258 C364.3 266.8, 360.2 269.8, 352.9 271.6 M367 258.8 C364.6 267.9, 363.9 269.2, 356.1 271.3 M355.5 271.3 C333.1 270, 313.1 270.9, 260.2 267.8 M354 271 C325 269.2, 295 270, 257.1 270.1 M258 270 C248.3 268, 248 266.6, 246.4 260 M257.4 268.4 C251.4 270.5, 246.8 266.7, 246.1 259.5 M247.7 257.7 C242.2 201.9, 244 148.6, 247 40.2 M246.8 258.1 C246.5 173.7, 246.8 89.5, 245.5 42.1 M246 42 C247.5 32.4, 248.2 29.8, 258.4 31.8 M247.7 42.2 C247.2 36, 252.5 31.1, 256.4 32.2 M258 30 C258 30, 258 30, 258 30 M258 30 C258 30, 258 30, 258 30"/><text class="sk-t sk-b" x="306" y="131.2" font-size="20" text-anchor="middle">one</text><text class="sk-t sk-b" x="306" y="156.8" font-size="20" text-anchor="middle">language</text><text class="sk-t sk-b" x="306" y="182.4" font-size="20" text-anchor="middle">model</text><path class="sk-l1 sk-thick" d="M206.4 57.6 C213.5 60.2, 222 59.2, 239.9 60.1 M208.6 57.6 C214.6 57.4, 222.4 57.7, 241.1 58.6"/><path class="sk-l1" d="M242.6 57.5 C240 59.7, 238.3 61.1, 230.6 64.8 M242.3 58.4 C239.7 60, 237.1 61.5, 230.7 64.8"/><path class="sk-l1" d="M242.1 58.6 C239.1 56.6, 237.3 55.8, 231 50.8 M241.7 58.1 C239.2 56.6, 236.3 54.6, 230.9 51.3"/><path class="sk-l3 sk-thick" d="M207.1 242.6 C214.6 240.7, 222.4 243.4, 243.9 243.2 M207.5 241.4 C217.1 242.8, 225.9 241.3, 242.5 241.8"/><path class="sk-l3" d="M241.2 241.8 C240.3 242.7, 236.8 245.4, 230.4 248.5 M242 242.3 C238.3 244.1, 235.4 246.1, 231.2 248.5"/><path class="sk-l3" d="M242.3 241.4 C239.5 241.1, 237.4 238.5, 230.9 236 M242.1 242 C238.6 240, 234.6 237.6, 230.6 235"/><path class="sk-l2 sk-thick" d="M369.7 59.6 C383.8 58.5, 396.8 55.9, 435.4 58.3 M370.7 57.2 C391.9 58.1, 414.1 59.1, 433.7 56.9"/><path class="sk-l2" d="M433.4 58.2 C431.2 59.2, 428.9 60.1, 422.3 64.2 M434.4 58.2 C429.8 60.3, 425.7 62.9, 422.9 65"/><path class="sk-l2" d="M434.6 57.7 C431.9 56.3, 429.5 54.9, 422.7 51.7 M433.7 57.9 C430 55.3, 425.6 52.7, 423.1 51.5"/><text class="sk-t sk-c2" x="404" y="36" font-size="20" text-anchor="middle">[PRED]</text><circle class="sk-f2" cx="470" cy="58" r="28"/><path class="sk-l2" d="M458.9 32.2 C463.5 29.4, 471.4 28.7, 476.7 30.1 C481.9 31.5, 486.9 35.9, 490.2 40.7 C493.5 45.6, 497 53.1, 496.6 59.3 C496.3 65.5, 492.2 73.5, 488.1 77.9 C484.1 82.3, 477.8 85, 472.4 85.8 C467.1 86.6, 460.7 86, 456.1 82.7 C451.5 79.5, 446.8 72.4, 445 66.4 C443.1 60.5, 441.8 53.1, 444.9 47.1 C447.9 41, 459.3 33, 463.1 30.1 C466.9 27.3, 467.7 29.4, 467.5 30 M458.8 33.6 C463.6 31, 470.7 30.7, 476.3 32 C482 33.2, 489.3 36.3, 492.7 41.2 C496 46.1, 497.2 55, 496.4 61.4 C495.7 67.7, 492.3 74.8, 488.2 79.2 C484.2 83.6, 477.6 87.5, 472.2 87.8 C466.9 88.2, 460.7 85, 456.1 81.2 C451.5 77.4, 446 70.8, 444.4 64.9 C442.8 59.1, 444.2 51.6, 446.3 46 C448.5 40.4, 455 33.4, 457.2 31.4 C459.4 29.3, 459 32.9, 459.4 33.5"/><text class="sk-t sk-b" x="470" y="64.63" font-size="19.5" text-anchor="middle">guess</text><path class="sk-l3 sk-thick" d="M369.1 243.4 C382.4 244.2, 394.3 242.1, 431.9 244 M370 242.3 C384.3 241.5, 399.9 242.2, 433.3 242.1"/><path class="sk-l3" d="M433.2 242.1 C432.3 243.5, 429.7 244.6, 422.6 248.8 M434.1 241.8 C430.9 243.2, 428.4 244.9, 422.8 248.6"/><path class="sk-l3" d="M434.3 241.7 C431.3 240.5, 430.2 239.2, 423.1 234.8 M434.3 242.3 C431.3 240.6, 428.3 238.6, 423 235.1"/><circle class="sk-f3" cx="470" cy="242" r="28"/><path class="sk-l3" d="M456.7 216.4 C461.4 213.3, 470.5 212.4, 476.1 213.7 C481.7 215.1, 487.1 219.7, 490.5 224.4 C493.9 229, 496.5 235.4, 496.4 241.6 C496.3 247.8, 493.6 256.6, 490 261.5 C486.4 266.4, 480.5 270, 474.9 271 C469.2 272.1, 461 271.3, 455.9 267.9 C450.8 264.4, 446.1 256.6, 444.2 250.4 C442.3 244.2, 441.8 236.6, 444.6 230.6 C447.5 224.5, 457.6 216.8, 461.3 213.9 C465.1 211.1, 466.9 213.3, 467.2 213.6 M468.6 213.3 C474.2 212.6, 483.9 214.8, 488.3 218.8 C492.8 222.7, 494.8 230.6, 495.3 237.1 C495.9 243.6, 494.4 252.2, 491.5 257.6 C488.6 263.1, 483 267.7, 478.1 269.7 C473.2 271.8, 467 271.8, 462.1 269.7 C457.1 267.6, 451.5 262.5, 448.4 257 C445.2 251.5, 442.5 242.8, 443.2 236.8 C443.9 230.7, 448.2 224.9, 452.5 220.6 C456.9 216.3, 466.4 212.5, 469.1 211.1 C471.8 209.8, 468.5 211.4, 468.8 212.3"/><text class="sk-t sk-b" x="470" y="248.63" font-size="19.5" text-anchor="middle">true</text><path class="sk-lbad" d="M468.4 93.2 C466.8 117.3, 469.2 138.9, 468.8 207.4 M469.4 91.3 C468.8 128.8, 468.2 165.4, 469 207"/><path class="sk-lbad" d="M470.6 208 C468.7 206.1, 468.2 203.8, 463.4 197.6 M469.9 208.2 C468.1 204.5, 465.6 200.6, 463.1 197.2"/><path class="sk-lbad" d="M470.1 207.6 C472 205.9, 472.5 203.9, 477.2 196.9 M470.1 208 C472.6 204.1, 474.5 199.8, 476.7 197.1"/><path class="sk-lbad" d="M469.1 205.8 C469.9 184.1, 471.6 163, 468.4 90.5 M470.5 207.1 C470.1 164.3, 470.6 121.3, 470.4 92.4"/><path class="sk-lbad" d="M469.2 92.4 C471.7 93.6, 472 97, 476.6 103.5 M470.3 92.2 C472.4 96.4, 475.2 100.8, 477 103.2"/><path class="sk-lbad" d="M470.3 92 C468.2 94.9, 467.2 97.2, 463.7 102.9 M469.7 91.9 C468.8 94.3, 467.2 96.5, 463 103.1"/><text class="sk-t sk-cbad sk-b" x="486" y="156" font-size="20" text-anchor="start">cosine</text><text class="sk-t sk-b" x="300" y="308" font-size="21" text-anchor="middle">+ the usual loss on the next word</text></svg><figcaption>LLM-JEPA. The same language model embeds the request and the code. The extra term asks that one foretells the other.</figcaption></figure>

The authors report large gains in some cells and almost none in others:

| Model and task, exact answers in % | Next-word loss | With the JEPA term |
|---|---|---|
| Llama-3.2-1B, NL-RX-SYNTH | 57.29 ± 5.32 | **71.46 ± 1.34** |
| OLMo-2-1B, NL-RX-SYNTH | 87.09 | 87.52 |
| Llama-3.2-1B, NL-RX-TURK | 22.49 ± 1.91 | **30.94 ± 1.13** |
| Llama-3.2-1B, GSM8K | 32.36 | 36.36 |

These are means of five seeds. Training needs a second pass through the model, and use costs nothing extra. For each cell the authors show the best of several settings of $$\lambda$$ and of the number of tokens.

One line in the appendix says more than the large table. With the JEPA term **alone**, accuracy is 0.00%, and the model writes nothing. The model needs the next-word loss to write at all. This is a JEPA that helps a language model, and it is not a replacement for one.

## Did the gain hold for others?

In May 2026 Biswa Sengupta (JPMorgan) tested 22 extra training losses on the same family of tasks, with Llama-3.2-1B. Some of them borrow from JEPA. The best gained 2.5 points (p = 0.003). The paper reports that no gain survives a correction for many tries. For 22 tries the limit at the 5% level is 0.05/22 = 0.0023, and 0.003 just misses it.

This is often told as "LLM-JEPA failed to repeat". **The paper does not claim that.**

It did not run the recipe with two views and [PRED] tokens, and it says that the full recipe was not tested. Most of its cells have three seeds. Its starting points differ too: its plain model reaches about 89% on SYNTH where the LLM-JEPA paper has 57%. It trains small added matrices (LoRA) and tests on 500 examples, so the two numbers are not one experiment.

The other side has support as well. In October 2026 another group, with its own method to promote, ran LLM-JEPA again with the same five seeds. Its chart shows about 57% to 71% on SYNTH and 22% to 31% on TURK, as in the first paper. So the gain can be repeated in that setting. What we do not know is how much is left above a strong starting point.

> [!PAPER] Sengupta (May 2026, preprint) · page 10
> [![Paragraph of the paper: one loss stands at plus 2.73 points on seed 0 and falls to plus 0.40 as the mean of three seeds](/img/jepa/papers/g8-seed-zero.png)](/img/jepa/papers/g8-seed-zero.png)
>
> **What it says:** one loss gained 2.73 points with the first seed. The mean of three seeds was +0.40. The author calls the first value a "single-sample artefact".
>
> **What it means:** a paper that had stopped after one seed would have printed a table with a clear winner. Two more seeds took most of the gain away.

## How often does luck look like progress?

We can compute this. In that paper the three scores of the plain model on TURK spread by 1.68 points. Suppose that all 22 extra losses do **nothing**. Draw a test score for each of them from a bell curve with this spread, each draw independent. Subtract the score of the plain model. Repeat for 20,000 invented papers:

```python
def study(rng, n):
    """One paper that tries 22 useless losses, n seeds each. The plain model and every loss have the same true score, 0."""
    plain = rng.normal(0, SPREAD, (STUDIES, 1, n))
    extra = rng.normal(0, SPREAD, (STUDIES, LOSSES, n))
    d = extra - plain                       # gain of every loss, seed by seed
    mean = d.mean(2)
```

```
seeds | one loss gains 2.5+ | best of 22 gains 2.5+ | typical best gain | some p < 0.05 | some p < 0.05/22
    1 |               14.5% |                 64.2% |             +3.19 |             - |                -
    3 |                3.4% |                 27.3% |             +1.84 |         44.2% |             4.7%
    5 |                0.9% |                 10.5% |             +1.43 |         40.2% |             4.3%
   10 |                0.0% |                  0.7% |             +1.01 |         37.2% |             3.8%
```

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="Chance that a useless loss shows a gain of 2.5 points or more. The best of 22 useless losses does so in 64 percent of papers with one seed, 27 percent with three, 10 percent with five, and 1 percent with ten."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="280.0" x2="560" y2="280.0"/><text class="t-tick" x="56.0" y="284.0" text-anchor="end">0%</text><line class="grid" x1="64" y1="217.5" x2="560" y2="217.5"/><text class="t-tick" x="56.0" y="221.5" text-anchor="end">20%</text><line class="grid" x1="64" y1="155.0" x2="560" y2="155.0"/><text class="t-tick" x="56.0" y="159.0" text-anchor="end">40%</text><line class="grid" x1="64" y1="92.5" x2="560" y2="92.5"/><text class="t-tick" x="56.0" y="96.5" text-anchor="end">60%</text><line class="grid" x1="64" y1="30.0" x2="560" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">80%</text><text class="t-tick" x="64.0" y="300.0" text-anchor="middle">1</text><text class="t-tick" x="174.2" y="300.0" text-anchor="middle">3</text><text class="t-tick" x="284.4" y="300.0" text-anchor="middle">5</text><text class="t-tick" x="560.0" y="300.0" text-anchor="middle">10</text><line class="axis" x1="64" y1="280" x2="560" y2="280"/><polyline class="l2" points="64.0,80.0 174.2,195.6 284.4,248.8 560.0,276.9"/><g class="mark"><title>best of 22, 1: 64%</title><circle class="s2 ring" cx="64.0" cy="80.0" r="5"/></g><g class="mark"><title>best of 22, 3: 27%</title><circle class="s2 ring" cx="174.2" cy="195.6" r="5"/></g><g class="mark"><title>best of 22, 5: 10%</title><circle class="s2 ring" cx="284.4" cy="248.8" r="5"/></g><g class="mark"><title>best of 22, 10: 1%</title><circle class="s2 ring" cx="560.0" cy="276.9" r="5"/></g><polyline class="l1" points="64.0,233.1 174.2,270.6 284.4,276.9 560.0,280.0"/><g class="mark"><title>one loss, 1: 15%</title><circle class="s1 ring" cx="64.0" cy="233.1" r="5"/></g><g class="mark"><title>one loss, 3: 3%</title><circle class="s1 ring" cx="174.2" cy="270.6" r="5"/></g><g class="mark"><title>one loss, 5: 1%</title><circle class="s1 ring" cx="284.4" cy="276.9" r="5"/></g><g class="mark"><title>one loss, 10: 0%</title><circle class="s1 ring" cx="560.0" cy="280.0" r="5"/></g><line class="grid" x1="566.0" y1="276.9" x2="576.0" y2="276.9"/><rect class="s2" x="580.0" y="271.9" width="10" height="10" rx="2"/><text class="t-note" x="596.0" y="280.9" text-anchor="start">best of 22: 1%</text><line class="grid" x1="566.0" y1="280.0" x2="576.0" y2="293.9"/><rect class="s1" x="580.0" y="288.9" width="10" height="10" rx="2"/><text class="t-note" x="596.0" y="297.9" text-anchor="start">one loss: 0%</text><text class="t-tick" x="312.0" y="320.0" text-anchor="middle">seeds for each loss</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">chance of a false "+2.5 points", %</text></svg><figcaption>The chance that a useless loss shows +2.5 points. Trying many things and showing the best is the main danger. More seeds help, and ten are almost safe here.</figcaption></figure>

With one seed, two of three such papers would report a gain of 2.5 points or more from a useless idea. With three seeds it is still one of four. Read the last two columns as well. The p-value asks how often luck alone gives such a gain (a one-sided t-test here). With 22 tries, "p < 0.05" appears somewhere in about 40% of the papers, and more seeds hardly change that. Dividing the limit by 22 does.

By hand, for one loss and one seed: the difference of two scores spreads by $$1.68\sqrt2=2.38$$. A gain of 2.5 is then $$2.5/2.38=1.05$$ spreads above zero, and a bell curve exceeds that in 14.7% of draws. The simulation gives 14.5%. If a method and the plain model share their seeds, good and bad luck partly cancel, and the real risk is smaller than here.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g8_seeds"></div><figcaption>Each pillar is the mean gain of one loss. Add seeds and watch the false winner sink. In the second mode one loss truly helps, and with ten seeds only that pillar is above +2.5.</figcaption></figure>

## Second way out: smooth paths

**Semantic tube prediction** (February 2026) needs no pairs. It looks at the embeddings $$h_s$$, $$h_r$$ and $$h_t$$ of three words in one text, in this order. It asks that the path between them does not bend:

$$
\mathcal L=\mathcal L_{\text{next word}}+\lambda\big[1-\cos(h_t-h_r,\;h_r-h_s)\big],\qquad s<r<t
$$

The bracket is 0 when the step from $$s$$ to $$r$$ and the step from $$r$$ to $$t$$ have the same direction. It is 1 when they stand at a right angle. The weight $$\lambda$$ is small, 0.02 in the best runs.

The authors report that 1/16 of the examples, each used 16 times as often, then match ordinary training on all of them, about 57%. They show this on SYNTH, with five seeds. It helps the usual loss, again, and does not replace it. Sengupta's study names a full test of this method as open.

## Third way out: predict steps, not words

**Language-Reasoning JEPA** (December 2026, accepted for ICLR 2027) changes what is predicted. In a puzzle, the state after a step is fixed by the state before it and the step. There is no hot or cold. The model is trained from nothing with a prediction loss plus [SIGReg](jepa-sigreg.md), and no loss on words at all. A second part, trained with it, learns how many steps are left.

The authors test it on puzzles that need more steps than any puzzle in training. It solves all of them when it may use 1.25 times the shortest number of steps. Language models with 20 to 90 million parameters reach 0 to 12%.

The fine print belongs to the result. The puzzles are synthetic, each step has one sure result, the list of allowed steps is given, and a perfect program carries them out. A frozen language model with the same extra part also reaches 100% in one of the settings. Without SIGReg the encoder collapses to nearly one point. On word problems from a second synthetic set it is well below the language models. So this supports one claim: **JEPA can plan over text when the state and the chosen step fix the next state.**

Proteins are a neighbour of text. ProteinJEPA (May 2026) keeps the loss on masked letters and adds a latent one. When it continues the training of finished protein models with equal compute, it wins 78 of 114 comparisons, by a small margin. From random weights the gain is not reliable. With the latent loss alone it loses on 17 of 19 tasks. It is the same pattern.

## What we take from this

| Idea | What makes it work | Evidence |
|---|---|---|
| Hide words, predict the embedding | averaged, normalised targets (data2vec) | worked in 2022, the image recipe failed in 2026 |
| Two views + next-word loss | the views share their meaning | authors and one other group, same five seeds |
| Smooth path + next-word loss | no free choice involved | authors, five seeds |
| Steps of a puzzle + SIGReg | the next state is fixed | authors, synthetic puzzles |

Our reading: text has no law against JEPA. It has many places where the future is open, and one guess under a squared error cannot clearly say "either of these". The hidden variable $$z$$ of [energy and probability](jepa-energy-and-probability.md) was made for this, and we found no text model that uses it well.

## Summary

- Under a squared error the best guess is the average of the possible targets. For opposite words it is no word.
- The spread of the targets cannot be learned away. In a JEPA the encoder can *hide* it, by moving different words to one point.
- In one careful study, the image recipe worked on pictures and fell to guessing on sentences. data2vec, with other targets, did work on text.
- LLM-JEPA predicts code from a request and keeps the next-word loss. With the JEPA term alone it writes nothing.
- Another group saw the same gain with the same seeds. A test of 22 other losses, from a stronger start, found no sure gain.
- With 22 useless ideas and one seed, the best one shows +2.5 points in 64% of our simulated papers.
- JEPA fits better where the state and the step fix what comes next, as in puzzles.

Sound, graphs, heartbeats and tables lie between pictures and words, and the results differ just as much.

## References

1. Dinh and Vo (2026). [The JEPA Paradox in Language: The Geometry of Linguistic Alternatives](https://arxiv.org/abs/2607.23531). Preprint.
2. Huang, LeCun and Balestriero (2025). [LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252). Version 2.
3. Sengupta (2026). [Representation Without Reward: A JEPA Audit for LLM Fine-Tuning](https://arxiv.org/abs/2605.15394). Preprint.
4. Huang, LeCun and Balestriero (2026). [Semantic Tube Prediction: Beating LLM Data Efficiency with JEPA](https://arxiv.org/abs/2602.22617). Preprint.
5. Laitenberger, Haller and Akbik (2026). [Language-Reasoning JEPA: A Latent World Model for Planning over Language](https://arxiv.org/abs/2612.35332). ICLR 2027.
6. Baevski et al. (2022). [data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language](https://arxiv.org/abs/2202.03555).
7. Nguyen et al. (2026). [ControlJEPA: Principled Trajectory Regularization via Lyapunov Tube Loss](https://arxiv.org/abs/2610.24951). Preprint, October 2026.
8. Ofer, Linial and Shahaf (2026). [ProteinJEPA: Latent Prediction Improves Protein Language Model Pretraining](https://arxiv.org/abs/2605.07554).
