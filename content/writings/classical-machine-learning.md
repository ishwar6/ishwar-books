---
title: "The Best Line: Learning Before Computers"
description: "How a lost planet, the heights of 928 children and a thesis about motorways gave us least squares, regression, the sigmoid and the softmax of today."
date: 2026-10-21
tags: [history, machine-learning, statistics]
series: "How AI Got Here"
series_part: 15
motif: grid
accent: "#5fd4b0"
---

On the first day of 1801, in Palermo, the astronomer Giuseppe Piazzi saw a small point of light that moved among the stars. He could follow it only until 11 February. Then it was lost. The new "planet" was Ceres, and nobody knew where to look for it next.

Carl Friedrich Gauss was 24. He had Piazzi's few measurements, and every measurement had a small error in it. From them he computed a path. In December of that year, an astronomer looked where Gauss's numbers said, and Ceres was there.

That is the problem of this page. You have some examples, they are noisy, and you must say something about a case that you have not seen. People solved it long before there were computers, and we still use their answers.

> [!TIP] The whole idea in one minute
> Every method here predicts a new case from old cases with known answers.
>
> **Least squares** puts the best line through the examples. **Logistic regression** turns a weighted sum into the chance of "yes". **Softmax** does the same for many choices, and it is how the language models on this site turn scores into chances.

## 1805: the best line

### How the idea came

<figure class="narrow"><img src="/img/writings/history/img-h4-gauss.jpg" alt="A painted portrait of the young Gauss, with grey-blond hair, a white scarf and a dark coat" loading="lazy" /><figcaption>Gauss in 1803, two years after Ceres. Pastel by Johann Christian August Schwartz. Public domain, via Wikimedia Commons.</figcaption></figure>

Gauss told the story himself. In September 1801 he was busy with "a very different subject" when some ideas came to him about orbits. He feared that they would "be lost from neglect". Then the news of the lost planet gave him a reason to go on.

> "the first clear night, when the planet was sought for as directed by the numbers deduced from it, restored the fugitive to observation."
>
> Carl Friedrich Gauss, [preface of Theoria Motus](https://mathshistory.st-andrews.ac.uk/Extras/Gauss_preface/), 1809, translated by C. H. Davis

Who found the best way to treat the errors? In 1805, Adrien-Marie Legendre printed it in an appendix to a book about comets, and he gave it its name: the **method of least squares**. In 1809 Gauss printed it too, with one sentence that started a quarrel:

> "Our principle, which we have made use of since the year 1795, has lately been published by Legendre"
>
> Carl Friedrich Gauss, [Theoria Motus](https://archive.org/details/theoryofmotionof00gausrich), article 186, 1809, translated by C. H. Davis

So Legendre published first, and Gauss said that he had used it first. Historians still discuss how far his claim can be proved. You will also read that least squares found Ceres. Be careful with that: Gauss wrote that his first method for the orbit had "scarcely any trace of resemblance" to the one in his book.

### The idea and the equation

Push a stiff ruler into a cloud of dots, and tie each dot to it with a spring. The ruler comes to rest where the total energy in the springs is smallest. A spring that is stretched twice as far holds four times the energy.

<figure class="fig sketch"><svg viewBox="0 0 600 350" role="img" aria-label="Four dots hang from a stiff ruler by springs. The ruler settles where the total of the squared stretches is smallest."><path class="sk-l1 sk-thick" d="M39.1 247.8 C144.6 214.7, 247.9 179.2, 559.3 71 M39.8 248.3 C220.9 189.2, 403.3 127.4, 560 71.3"/><path class="sk-l2" d="M110.6 225 C112.4 224.4, 121.4 222.4, 119.8 221.5 C118.1 220.6, 100.8 220.5, 100.7 219.6 C100.6 218.6, 118.9 216.8, 119.1 215.8 C119.2 214.9, 101.7 214.7, 101.5 213.8 C101.4 212.9, 118.4 211.9, 118.2 210.7 C118.1 209.5, 100.6 207.7, 100.8 206.6 C101 205.5, 118 204.8, 119.5 204.1 C121 203.4, 111.2 203.1, 109.7 202.6 M109.8 224.4 C111.6 223.9, 121.1 223.6, 119.5 222.5 C117.8 221.5, 99.9 219.1, 99.9 218.1 C99.9 217.1, 119.2 217.2, 119.3 216.6 C119.4 216, 100.7 215.5, 100.7 214.4 C100.6 213.4, 118.8 211.2, 118.9 210.1 C119 209, 101.2 209, 101.2 207.9 C101.2 206.9, 117.3 204.6, 118.9 203.6 C120.6 202.6, 112.4 202.1, 111.1 202"/><circle class="sk-f3" cx="110" cy="201.6796167822927" r="11"/><path class="sk-l3" d="M111.3 190.8 C113.4 191.2, 116.8 192.4, 118.5 194.2 C120.2 196.1, 121.5 199.2, 121.4 201.7 C121.3 204.2, 119.3 207.4, 117.8 209.2 C116.2 211.1, 114.4 212.3, 112.1 212.8 C109.8 213.3, 105.9 213.4, 104 212.3 C102 211.2, 100.9 208.6, 100.4 206.3 C99.9 204, 100.4 200.7, 101.1 198.3 C101.8 195.9, 102.5 193.1, 104.7 191.9 C106.9 190.7, 112.5 191.2, 114.3 191.1 C116.1 191, 115.8 191, 115.6 191.2 M112.8 191.6 C115.1 192.2, 117.6 193.8, 118.9 195.5 C120.2 197.1, 121 199.5, 120.7 201.7 C120.4 204, 118.7 207.5, 117.2 209.1 C115.7 210.7, 113.5 210.9, 111.6 211.4 C109.7 211.9, 107.4 213, 105.8 212.2 C104.2 211.5, 103.1 209.3, 101.8 207.1 C100.6 204.9, 98.3 201.6, 98.5 199.2 C98.7 196.8, 100.7 194.2, 103.1 192.8 C105.4 191.4, 111.2 191, 112.6 190.9 C114 190.8, 112 192.2, 111.7 192.1"/><path class="sk-l2" d="M229.1 183.1 C230.7 184.5, 240.1 189.4, 238.8 192.7 C237.6 196.1, 221.7 199.9, 221.8 203 C221.8 206.1, 239.3 208.4, 239.3 211.4 C239.3 214.4, 221.8 217.8, 221.9 221 C221.9 224.2, 239.7 227.4, 239.7 230.7 C239.6 233.9, 221.7 237.4, 221.5 240.5 C221.3 243.6, 237 246.4, 238.4 249.5 C239.8 252.7, 231.4 257.5, 229.9 259.3 M230.3 184.8 C231.9 186.2, 239.5 190.4, 238 193.6 C236.6 196.9, 221.3 201.1, 221.6 204.1 C221.8 207.1, 239.7 209, 239.7 211.8 C239.6 214.6, 221.5 217.5, 221.2 220.9 C221 224.3, 238.1 228.8, 238.3 232.4 C238.4 235.9, 221.9 238.9, 222.2 242.1 C222.5 245.3, 238.7 248.6, 240.2 251.7 C241.7 254.8, 233.1 259.4, 231.3 260.8"/><circle class="sk-f3" cx="230" cy="259.84096465147013" r="11"/><path class="sk-l3" d="M227.1 249.7 C228.9 248.6, 231 248.5, 232.8 249.1 C234.6 249.6, 236.7 250.9, 238.1 253.2 C239.5 255.4, 241.1 259.7, 241.1 262.4 C241.1 265.1, 239.6 267.7, 238 269.3 C236.3 271, 233.7 272.5, 231.4 272.4 C229.1 272.3, 226.2 270, 224.4 268.5 C222.5 267, 220.6 265.5, 220.1 263.3 C219.7 261, 220.3 257.4, 221.8 255 C223.4 252.6, 227.8 249.7, 229.5 248.8 C231.1 247.9, 232 249.3, 231.9 249.6 M227.1 247.7 C229.2 246.7, 231.5 247, 233.8 248.4 C236.1 249.9, 239.8 254, 240.8 256.6 C241.8 259.2, 240.5 261.9, 239.7 264.1 C238.9 266.2, 237.8 268.1, 236.2 269.5 C234.5 270.9, 231.7 273.1, 229.6 272.7 C227.5 272.3, 225.1 269.3, 223.6 267.1 C222.2 264.9, 221 261.7, 221 259.5 C220.9 257.3, 222.3 255.6, 223.5 253.8 C224.6 252, 227.2 249.4, 227.9 248.7 C228.6 247.9, 227.8 249.4, 227.7 249.3"/><path class="sk-l2" d="M349.5 143.1 C351.2 141.5, 361.1 135.5, 359.7 132 C358.3 128.6, 341 125.6, 341 122.4 C341 119.2, 359.7 116.2, 359.6 112.8 C359.5 109.5, 340.5 105.5, 340.4 102.1 C340.3 98.7, 359.3 95.8, 359.2 92.5 C359.2 89.3, 340.3 85.7, 340.3 82.4 C340.3 79.1, 357.6 76.2, 359.3 72.8 C360.9 69.4, 351.6 63.7, 350 61.9 M350.9 142.4 C352.7 140.9, 361.1 136, 359.4 132.8 C357.6 129.6, 340.3 126.4, 340.4 123.3 C340.5 120.1, 359.8 117.3, 360.1 113.8 C360.3 110.3, 342.2 105.8, 341.8 102.2 C341.4 98.5, 357.9 95.3, 357.6 91.8 C357.4 88.4, 340.2 84.6, 340.4 81.5 C340.5 78.3, 357.2 76.4, 358.6 72.9 C360 69.5, 350.1 62.7, 348.8 60.8"/><circle class="sk-f3" cx="350" cy="62.00231252064751" r="11"/><path class="sk-l3" d="M351.9 52.4 C354.2 52.8, 357.3 54.2, 358.7 55.6 C360.1 57, 360.3 58.6, 360.1 60.6 C360 62.7, 359.2 66.2, 357.7 68.1 C356.3 69.9, 353.5 71.6, 351.5 72 C349.5 72.4, 347.7 71.2, 345.7 70.3 C343.7 69.4, 340.4 68.5, 339.4 66.4 C338.5 64.3, 339 59.9, 339.9 57.9 C340.8 55.8, 342.4 55, 344.5 54.1 C346.7 53.2, 351.4 52.8, 352.9 52.6 C354.3 52.3, 353.3 52.6, 353.2 52.6 M344.9 53.4 C346.5 52.2, 349.6 50.5, 351.5 51 C353.5 51.5, 354.9 54.6, 356.5 56.5 C358.1 58.5, 361.1 60.3, 361.1 62.5 C361.2 64.7, 358.6 68.2, 356.8 69.7 C355 71.2, 352 70.9, 350.3 71.4 C348.5 71.8, 347.8 73.3, 346.3 72.5 C344.8 71.8, 342.1 69.4, 341.3 66.8 C340.5 64.2, 341.1 59.2, 341.4 56.9 C341.8 54.6, 343.1 53.5, 343.5 52.8 C343.9 52.1, 343.3 52.9, 343.8 52.9"/><path class="sk-l2" d="M479.8 97.9 C481.5 98.7, 490.4 101.8, 488.8 103 C487.2 104.2, 470 104, 470.2 104.9 C470.4 105.9, 489.7 107.4, 489.8 108.7 C489.9 110, 470.9 111.6, 470.8 112.7 C470.6 113.8, 488.8 114.1, 488.8 115.3 C488.8 116.6, 471 119, 470.9 120.4 C470.8 121.7, 486.7 122.4, 488.2 123.6 C489.8 124.7, 481.4 126.6, 480.2 127.1 M478.6 99.4 C480.2 100, 489 100.7, 487.9 101.7 C486.8 102.7, 472.1 104.2, 472 105.5 C472 106.8, 487.6 108.1, 487.6 109.3 C487.7 110.6, 472 111.8, 472.3 113 C472.7 114.3, 490 115.8, 489.8 116.9 C489.7 118, 471.4 118.6, 471.4 119.7 C471.4 120.8, 488.6 122.4, 489.8 123.5 C491.1 124.6, 480.8 125.8, 479 126.2"/><circle class="sk-f3" cx="480" cy="126.67710604558968" r="11"/><path class="sk-l3" d="M475.5 115.8 C477.5 114.8, 480.6 116.5, 482.9 117.4 C485.1 118.3, 487.5 119.5, 488.8 121.3 C490.1 123, 491.1 125.8, 490.9 128 C490.6 130.3, 488.9 133.6, 487.2 135 C485.6 136.4, 483.3 136.7, 481 136.6 C478.7 136.5, 475.5 135.9, 473.6 134.6 C471.6 133.3, 469.8 131.1, 469.1 128.9 C468.5 126.7, 468.4 123.3, 469.6 121.4 C470.8 119.5, 475 118.4, 476.5 117.4 C478 116.4, 478.7 115.5, 478.7 115.4 M483.6 114.8 C486 115.4, 488.1 118.5, 489.1 120.3 C490.2 122.2, 489.8 123.4, 489.8 125.8 C489.8 128.3, 490.6 133, 489.2 134.7 C487.8 136.5, 484 136, 481.3 136.2 C478.7 136.3, 474.8 136.6, 473.2 135.5 C471.5 134.4, 471.8 131.8, 471.4 129.5 C471.1 127.3, 470.3 124.2, 471.1 121.9 C471.9 119.7, 474.3 117.1, 476.3 116 C478.3 115, 481.9 116, 483.2 115.9 C484.5 115.8, 484 115.3, 484 115.4"/><text class="sk-t sk-c1 sk-b" x="560" y="51.599999999999994" font-size="20" text-anchor="end">the ruler</text><text class="sk-t sk-c3 sk-b" x="136" y="148" font-size="20" text-anchor="start">an example</text><text class="sk-t sk-c2 sk-b" x="256" y="222" font-size="20" text-anchor="start">the error</text><text class="sk-t sk-b" x="300" y="322" font-size="21" text-anchor="middle">smallest total of (error × error) = the best line</text></svg><figcaption>The ruler is the model and each spring is an error. The dots stay in place and the springs run straight up and down, because the error is measured in the answer, not along the line.</figcaption></figure>

> [!DEFINITION] Linear regression
> A model that predicts a number as a weighted sum of inputs plus a constant. To **fit** it means to choose the weights that bring the predictions closest to the known answers.

$$
\min_{w,\,b} \; \sum_{i=1}^{n} \big( y_i - (w x_i + b) \big)^2
$$

There are $$n$$ examples. Example $$i$$ has an input $$x_i$$ and a true answer $$y_i$$. The line predicts $$w x_i + b$$, where $$w$$ is its slope and $$b$$ is its height at zero. The bracket is the error of that prediction. Squaring makes it positive, and makes a big error count much more than a small one. "min" says: choose the $$w$$ and $$b$$ that make the sum as small as it can be.

Try it on three points: $$(1, 2)$$, $$(2, 4)$$ and $$(3, 5)$$. Which line is better?

| Line | It predicts | Sum of squared errors |
|---|---|---|
| $$y = 2x$$ | 2, 4, 6 | 1 |
| $$y = 1.5x + 0.67$$ | 2.17, 3.67, 5.17 | 0.17 |

The first line hits two points exactly and misses the third by 1. The second hits none, and its sum is smaller. You can check this, and then try to beat it:

```python
points = [(1, 2), (2, 4), (3, 5)]
for w, b in [(2, 0), (1.5, 2 / 3)]:
    print(w, b, round(sum((y - (w * x + b)) ** 2 for x, y in points), 2))
```

For one input there is a direct answer, so you do not need to search. At the lowest point, a tiny change of $$w$$ or $$b$$ no longer helps. Write $$r_i = y_i - w x_i - b$$ for the error of example $$i$$. Then the condition is two equations: $$\sum_i r_i = 0$$ and $$\sum_i x_i r_i = 0$$. In words, the errors balance, and no trend is left in them. Solve the two for $$w$$ and $$b$$:

$$
w = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sum_i (x_i - \bar{x})^2}, \qquad b = \bar{y} - w\,\bar{x}
$$

Here $$\bar{x}$$ and $$\bar{y}$$ are the averages. For our three points, the averages are 2 and 3.67. The top sum is $$1.67 + 0 + 1.33 = 3$$ and the bottom sum is 2, so $$w = 1.5$$. Then $$b = 11/3 - 3 = 2/3$$, which we round to 0.67. That is the second line of the table, and no other straight line does better.

You can see these squares and add them up.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h4_ruler"></div><figcaption>A ruler and three points. On each error stands a real square, and the method makes the sum of their areas as small as it can. Start with the flat line, then press the other two and watch the squares shrink.</figcaption></figure>

(If all inputs are the same number, the bottom sum is 0. Then no single best slope exists.)

> [!DEFINITION] Loss function
> A number that says how wrong a model is on its examples. The sum of squared errors is one. To train a model is to make its loss small, and that is still true for the largest language models.

## 1886: Galton gives it a name

Why is this called "regression", a word that means going back? The name comes from Francis Galton in London. He wanted to know how height passes from parents to children. One thing did not fit. Children differ from their parents in both directions, so tall families should become ever more extreme. Yet a population looks much the same after many generations.

He remembered the moment when it became clear to him. He was walking in the grounds of Naworth Castle, and it began to rain:

> "A temporary shower drove me to seek refuge in a reddish recess in the rock by the side of the pathway. There the idea flashed across me, and I forgot everything else for a moment in my great delight."
>
> Francis Galton, [Memories of My Life](https://www.gutenberg.org/ebooks/78669), page 300, 1908

The idea was to measure how far each person is from the average, in units of the usual spread. To test it he needed data, so he offered prizes for family records. In 1886 he published the heights of 928 grown children of 205 couples. To compare men and women he multiplied every female height by 1.08. Then he took the average of father and mother, and called it the "mid-parent".

Very tall parents had tall children, but less extreme ones. Very short parents had short children, but less extreme ones. He called this "regression towards mediocrity".

[![Galton's plate of 1886: one line for the parents and a flatter line for their children](/img/writings/history/img-h4-plate.png)](/img/writings/history/img-h4-plate.png)

*Galton's own drawing, Plate IX of his [paper of 1886](https://galton.org/essays/1880-1889/galton-1886-jaigi-regression-stature.pdf). The steep line is the parents. The flatter line is their children. Public domain, scan from galton.org.*

Galton wrote on his drawing that the slope is 2 to 3. We gave his table to least squares:

[![Terminal: least squares on Galton's 928 children gives a slope of 0.646](/img/writings/history/h4_galton-run.png)](/img/writings/history/h4_galton-run.png)

The slope is $$1913.9 / 2961.4 = 0.646$$, close to his $$0.667$$. Parents who are 3 inches above the average have children who are, on average, about 2 inches above it (in his adjusted heights).

<figure class="fig"><svg viewBox="0 0 720 424" role="img" aria-label="Average height of the children for each height of the parents. The points follow a line that is flatter than the line of equality."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="62" y1="349.5" x2="502" y2="349.5"/><text class="t-tick" x="54.0" y="353.5" text-anchor="end">64</text><text class="t-tick" x="84.0" y="386.0" text-anchor="middle">64</text><line class="grid" x1="62" y1="283.5" x2="502" y2="283.5"/><text class="t-tick" x="54.0" y="287.5" text-anchor="end">66</text><text class="t-tick" x="172.0" y="386.0" text-anchor="middle">66</text><line class="grid" x1="62" y1="217.5" x2="502" y2="217.5"/><text class="t-tick" x="54.0" y="221.5" text-anchor="end">68</text><text class="t-tick" x="260.0" y="386.0" text-anchor="middle">68</text><line class="grid" x1="62" y1="151.5" x2="502" y2="151.5"/><text class="t-tick" x="54.0" y="155.5" text-anchor="end">70</text><text class="t-tick" x="348.0" y="386.0" text-anchor="middle">70</text><line class="grid" x1="62" y1="85.5" x2="502" y2="85.5"/><text class="t-tick" x="54.0" y="89.5" text-anchor="end">72</text><text class="t-tick" x="436.0" y="386.0" text-anchor="middle">72</text><line class="axis" x1="62" y1="366" x2="502" y2="366"/><line class="l4" stroke-dasharray="6 5" x1="84.0" y1="349.5" x2="480.0" y2="52.5"/><line class="l1" x1="84.0" y1="306.5" x2="480.0" y2="114.5"/><g class="mark"><title>parents 64.0 in: 14 children, average 65.31 in</title><circle class="s2 ring" cx="84.0" cy="306.4" r="5.3"/></g><g class="mark"><title>parents 64.5 in: 23 children, average 65.40 in</title><circle class="s2 ring" cx="106.0" cy="303.4" r="6.0"/></g><g class="mark"><title>parents 65.5 in: 66 children, average 66.71 in</title><circle class="s2 ring" cx="150.0" cy="260.2" r="8.0"/></g><g class="mark"><title>parents 66.5 in: 78 children, average 67.06 in</title><circle class="s2 ring" cx="194.0" cy="248.6" r="8.5"/></g><g class="mark"><title>parents 67.5 in: 211 children, average 67.59 in</title><circle class="s2 ring" cx="238.0" cy="231.1" r="12.0"/></g><g class="mark"><title>parents 68.5 in: 219 children, average 68.02 in</title><circle class="s2 ring" cx="282.0" cy="216.9" r="12.2"/></g><g class="mark"><title>parents 69.5 in: 183 children, average 68.71 in</title><circle class="s2 ring" cx="326.0" cy="194.2" r="11.4"/></g><g class="mark"><title>parents 70.5 in: 68 children, average 69.60 in</title><circle class="s2 ring" cx="370.0" cy="164.8" r="8.1"/></g><g class="mark"><title>parents 71.5 in: 43 children, average 70.08 in</title><circle class="s2 ring" cx="414.0" cy="148.7" r="7.1"/></g><g class="mark"><title>parents 72.5 in: 19 children, average 71.88 in</title><circle class="s2 ring" cx="458.0" cy="89.3" r="5.7"/></g><g class="mark"><title>parents 73.0 in: 4 children, average 72.95 in</title><circle class="s2 ring" cx="480.0" cy="54.1" r="4.2"/></g><text class="t-note" x="492.0" y="54.5" text-anchor="start">if children were</text><text class="t-note" x="492.0" y="72.5" text-anchor="start">just like their parents</text><text class="t-note" x="492.0" y="117.2" text-anchor="start">least squares:</text><text class="t-note" x="492.0" y="135.2" text-anchor="start">slope 0.646</text><text class="t-tick" x="282.0" y="408.0" text-anchor="middle">average height of the parents, inches</text><text class="t-tick" x="12.0" y="22.0" text-anchor="start">average height of their grown children, inches</text></svg><figcaption>Each dot is a group of children whose parents have about the same height, and a bigger dot is a bigger group. The children follow a flatter line than their parents. The few at the top right do not follow it well: there are only 4 children in the last group.</figcaption></figure>

> [!WARNING] A common mistake
> "Something pulls the family back to the average." No force is needed. We turned the question round, from child to parents, and the slope was 0.326: tall children also have less extreme parents. An extreme result is partly luck, and luck is not passed on. A team that wins every match in May will, on average, win fewer in June, even if nothing about the team has changed.

<figure class="narrow"><img src="/img/writings/history/img-galton.jpg" alt="A black-and-white photograph of Francis Galton as a young man, seated, in a dark coat" loading="lazy" /><figcaption>Francis Galton in the 1850s. Public domain, via Wikimedia Commons.</figcaption></figure>

## 1958: from a line to a probability

Will this loan be repaid? Is this e-mail spam? The answer is yes or no. A line can return 1.7 or $$-3$$, and neither is a probability.

The curve that repairs this is older than the problem. In the 1830s and 1840s, the Belgian Pierre-François Verhulst used an S-shaped curve for the growth of populations, and he named it **logistic**. In 1944 the physician Joseph Berkson proposed it for tests of how strong a drug or a poison is, and [coined the word "logit"](https://papers.tinbergen.nl/02119.pdf). In 1958 the statistician David Cox wrote the paper that is usually cited for [logistic regression](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x).

It works like a dimmer switch. A weighted sum far below zero means "almost surely no". Far above zero means "almost surely yes". Zero means 50-50.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="An S-shaped curve. Far to the left the output is near 0, in the middle it is one half, far to the right it is near 1. At a sum of 2 it is 0.88."><path class="sk-l0" d="M39.1 261.4 C146 263.7, 250.5 263.6, 565.3 261.4 M39.8 261.9 C223.4 264.6, 407.9 264.6, 566 261.7"/><path class="sk-l0 sk-dash" d="M40.4 62.8 C145 60, 251.1 60.3, 565.8 62.5 M39.9 61.6 C235.3 60.5, 430 61.2, 566.2 61.6"/><path class="sk-l1" d="M53.4 261.1 C56.6 261.1, 65.7 261.6, 71.5 261.4 C77.3 261.2, 82.2 260.1, 88.1 259.9 C93.9 259.6, 100.6 260.1, 106.6 260 C112.5 259.9, 118 259.8, 123.8 259.3 C129.6 258.7, 135.6 257.4, 141.5 256.6 C147.5 255.8, 153.5 255.6, 159.4 254.5 C165.2 253.4, 170.8 251.4, 176.8 249.9 C182.7 248.4, 189.1 247.4, 195.1 245.5 C201.1 243.7, 206.9 241.8, 212.7 238.9 C218.6 236, 224.4 232, 230.1 228.3 C235.9 224.5, 241.5 221.1, 247.2 216.6 C253 212, 259.1 206.7, 264.9 200.9 C270.7 195.1, 276 188.2, 282 181.8 C287.9 175.4, 294.6 169, 300.6 162.2 C306.5 155.5, 311.8 147.7, 317.7 141.5 C323.6 135.2, 330 130, 336 124.6 C341.9 119.2, 347.7 113.8, 353.4 109 C359.2 104.2, 364.9 99.7, 370.6 95.8 C376.2 92, 381.6 89.1, 387.4 86.1 C393.2 83.1, 399.3 79.9, 405.3 77.9 C411.3 75.8, 417.5 75, 423.6 73.8 C429.6 72.6, 436 71.5, 441.6 70.5 C447.3 69.5, 451.9 68.7, 457.5 67.9 C463.1 67.2, 469.1 66.5, 475.2 66 C481.3 65.5, 488.2 64.9, 494.2 64.7 C500.3 64.4, 505.6 64.8, 511.4 64.4 C517.1 64, 522.9 62.4, 528.7 62.2 C534.4 62, 543.1 63.2, 545.9 63.4 M52.2 260.3 C55.4 259.9, 64.7 260, 70.9 260.1 C77.2 260.1, 84 261, 90 260.6 C95.9 260.3, 101 258.8, 106.9 258.2 C112.8 257.6, 119.4 257.6, 125.4 257.2 C131.3 256.8, 136.9 256.3, 142.6 255.7 C148.4 255.1, 154.4 254.7, 159.9 253.7 C165.5 252.6, 170.2 250.8, 175.9 249.3 C181.7 247.8, 188.4 246.3, 194.2 244.6 C200 242.8, 204.8 241.5, 210.9 238.9 C216.9 236.3, 224.8 232.6, 230.7 228.9 C236.5 225.2, 240.4 221.4, 246.2 216.7 C251.9 212, 259.3 206.5, 265.2 200.7 C271 194.9, 275.2 188.1, 281.2 181.7 C287.2 175.2, 294.9 168.5, 301.1 161.9 C307.3 155.3, 312.8 148.6, 318.5 142 C324.2 135.5, 329.7 128.6, 335.4 122.7 C341.1 116.9, 347.1 111.3, 352.8 106.9 C358.5 102.5, 363.8 99.8, 369.6 96.2 C375.4 92.5, 381.7 87.6, 387.5 84.8 C393.3 82, 398.2 81.4, 404.3 79.4 C410.4 77.4, 417.7 74.4, 424 72.9 C430.3 71.4, 436.3 71.1, 442.1 70.2 C447.8 69.3, 452.6 68.2, 458.3 67.5 C464 66.9, 470.3 66.9, 476 66.4 C481.8 65.9, 486.5 65, 492.6 64.7 C498.7 64.4, 506.4 64.7, 512.6 64.5 C518.8 64.2, 524.2 63.7, 529.7 63.3 C535.2 62.9, 543 62.3, 545.8 62.1"/><circle class="sk-f3" cx="300" cy="162" r="10"/><path class="sk-l3" d="M299.3 152 C301.1 151.7, 302.8 153.2, 304.3 154.5 C305.7 155.8, 307.5 157.9, 308.1 160 C308.7 162, 308.6 165.1, 307.9 166.8 C307.1 168.6, 305.6 169.8, 303.7 170.7 C301.8 171.5, 298.7 172.5, 296.7 171.9 C294.7 171.3, 292.6 168.8, 291.7 167.2 C290.8 165.5, 290.8 164.2, 291.2 162 C291.5 159.8, 292.1 155.6, 293.7 154 C295.2 152.3, 299.2 152.4, 300.4 151.9 C301.5 151.4, 300.8 150.6, 300.7 150.9 M300 150.1 C301.7 149.7, 304.5 150.5, 305.8 152.2 C307.2 154, 308 158.3, 308.3 160.6 C308.6 162.8, 308.8 163.8, 307.7 165.8 C306.7 167.7, 303.6 171.6, 301.9 172.5 C300.3 173.4, 299.4 172, 297.9 171.2 C296.5 170.4, 294.6 169.6, 293.4 167.9 C292.2 166.1, 290.5 162.8, 290.5 160.7 C290.6 158.6, 292.4 156.6, 293.8 155.2 C295.1 153.7, 297.4 152.3, 298.6 151.9 C299.9 151.5, 301 152.6, 301.4 152.8"/><circle class="sk-f2" cx="388" cy="86" r="10"/><path class="sk-l2" d="M385.5 76.8 C387.1 75.9, 388.9 75.7, 390.5 76.2 C392.2 76.7, 394 77.8, 395.3 79.9 C396.6 81.9, 398.2 85.9, 398.2 88.4 C398.2 90.9, 396.8 93.2, 395.3 94.7 C393.9 96.2, 391.4 97.7, 389.4 97.5 C387.3 97.4, 384.7 95.2, 382.9 93.8 C381.2 92.5, 379.4 91.2, 379.1 89.2 C378.7 87.2, 379.3 83.8, 380.7 81.6 C382.1 79.4, 386 76.8, 387.6 76 C389.1 75.2, 389.8 76.5, 389.7 76.7 M385.3 74.9 C387.2 74, 389.3 74.1, 391.4 75.5 C393.5 76.9, 397 80.7, 397.9 83.1 C398.8 85.5, 397.5 87.9, 396.8 89.9 C396.1 91.8, 395.2 93.4, 393.7 94.8 C392.2 96.1, 389.6 98.2, 387.7 97.8 C385.8 97.4, 383.6 94.6, 382.3 92.5 C381 90.5, 379.9 87.6, 379.9 85.7 C379.9 83.7, 381.2 82.3, 382.2 80.6 C383.2 79, 385.5 76.6, 386.1 75.9 C386.7 75.2, 386 76.6, 385.9 76.5"/><text class="sk-t sk-c3 sk-b" x="320" y="184" font-size="20" text-anchor="start">sum 0: 0.5</text><text class="sk-t sk-c2 sk-b" x="408" y="116" font-size="20" text-anchor="start">sum 2: 0.88</text><text class="sk-t" x="44" y="240" font-size="20" text-anchor="start">almost surely no</text><text class="sk-t" x="566" y="46" font-size="20" text-anchor="end">almost surely yes</text><text class="sk-t sk-b" x="300" y="308" font-size="21" text-anchor="middle">the weighted sum: any number, from low to high</text></svg><figcaption>The sum can be any number. The curve turns it into a number between 0 and 1.</figcaption></figure>

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = \sum_j w_j x_j + b
$$

$$z$$ is the weighted sum of the inputs $$x_j$$ with weights $$w_j$$, plus a constant $$b$$. The letter $$e$$ is the number 2.718. $$\sigma$$ is called the **sigmoid**, and $$p$$ is the predicted probability of "yes".

The weights are not the ones of the best line. They are learned for this curve, so we need a loss for probabilities. The **log loss** is $$-\ln p$$ when the true answer is yes, and $$-\ln(1 - p)$$ when it is no. It is small for a good guess and very large for a confident wrong one.

Take $$x = 1.5$$, $$w = 2$$ and $$b = -1$$. Then $$z = 2 \times 1.5 - 1 = 2$$ and $$p = 1 / (1 + 0.135) = 0.88$$. If the answer is yes, the loss is $$-\ln 0.88 = 0.13$$. If it is no, the loss is $$-\ln 0.12 = 2.1$$.

There is no direct formula for the best weights here. We walk downhill instead. The slope of the log loss with respect to $$z$$ is $$p - y$$, and $$z$$ contains $$w$$ times $$x$$. So for one example with the true answer $$y$$ (1 for yes, 0 for no), one step is:

$$
w \leftarrow w - \eta\,(p - y)\,x, \qquad b \leftarrow b - \eta\,(p - y)
$$

The arrow means "replace with", and $$\eta$$ (eta) is the size of the step. The rule is easy to read: prediction minus truth, times the input. In our example the answer is yes, so $$p - y = 0.88 - 1 = -0.12$$. 

With $$\eta = 0.1$$, the weight goes from 2 to $$2 + 0.1 \times 0.12 \times 1.5 = 2.018$$. The next time, this case gets a slightly higher probability.

(If one cut separates all the examples perfectly, the weights would grow without end. People stop early, or add a price for large weights.) Networks with billions of weights learn with steps of the same kind.

### A thesis about motorways, and a Nobel Prize

What if there are more than two answers? In 1965 a student at Berkeley, Phoebe Cottingham, asked the economist Daniel McFadden for help. Her thesis was about how the California highway department chose the routes of its motorways. McFadden later told the story in his Nobel lecture:

> "The problem was to devise a computationally tractable model of economic decision making that yielded choice probabilities"
>
> Daniel McFadden, [Nobel lecture](https://eml.berkeley.edu/~mcfadden/nobel/final-nobel.pdf), 2000, prize in economic sciences

<figure class="narrow"><img src="/img/writings/history/img-h4-mcfadden.jpg" alt="Daniel McFadden speaking on a stage, with white hair, a beard and glasses" loading="lazy" /><figcaption>Daniel McFadden in 2014. Photo: Bengt Oberger, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

He took a rule from the psychologist Duncan Luce. Each route got a score $$V$$, made of its cost, its length and the park land that it would take:

$$
P(i) = \frac{e^{V_i}}{\sum_k e^{V_k}}
$$

$$V_i$$ is the score of choice $$i$$, and the sum below the line runs over all the choices $$k$$. Three routes with scores 2, 1 and 0 give 7.39, 2.72 and 1. Their sum is 11.11, so the probabilities are 0.67, 0.24 and 0.09. With two choices it becomes the sigmoid again: $$P(1) = \sigma(V_1 - V_2)$$. Scores 2 and 0 give $$7.39 / 8.39 = 0.88$$, the same number as above.

McFadden's program was not ready in time for her thesis. But look at the formula. Today's language models give a score to each possible next **token** (a word or a piece of a word). Almost always, this same formula turns the scores into probabilities. There it is called **softmax**.

The loss is the one from above, with the chance of the right choice: $$-\ln P$$. If the first of our three choices was right, it is $$-\ln 0.67 = 0.41$$. Language models are trained to make exactly this number small.

## What came of it, and what may come next

Gauss and Galton would recognise much of a modern network. Each of its small units still takes a weighted sum. McFadden's formula turns its scores into chances. Its training still makes a loss small, one step at a time. What changed is the number of weights, and that a network learns its own inputs for the last step. In all the methods of this page, a person chose them.

One question is still open. When a model says "90% sure", is it right nine times in ten? A study of 2017 found that modern networks were often [too sure of themselves](https://arxiv.org/abs/1706.04599), more than small old ones. How a model can know what it does not know is an active question for language models too.

> [!NOTE] A thought
> We like these old methods because you can argue with them. You can point at a weight and ask why it is there. Before you train something large, fit a line first. If the line is almost as good, you have saved a lot of money, and you have learned something about your data.

> [!TAKEAWAYS]
> - Least squares chooses the line with the smallest sum of squared errors. Legendre published it in 1805; Gauss said that he had used it since 1795.
> - Galton's table gives a slope of 0.646: extreme parents have less extreme children, and no force is needed to explain it.
> - Logistic regression turns a weighted sum into a probability, and learns by steps of "prediction minus truth, times input".
> - McFadden's formula for many choices is the softmax that today's language models use to choose the next token.

## Check yourself

<details><summary>Why does least squares use the square of the error?</summary>

It makes every error positive, so that errors above and below the line cannot cancel. It also makes a big error count much more than a small one. And it gives a direct formula for the best line.

</details>

<details><summary>A student gets the best mark in the first test and a lower one in the second. Did the praise make the student lazy?</summary>

You cannot tell from this. The best mark is partly skill and partly luck. On average the luck is smaller the next time. So a lower mark is no surprise, even if nothing has changed. That is regression to the mean.

</details>

<details><summary>Three choices have scores 1, 1 and 1. What does McFadden's formula give?</summary>

Each choice gets $$e^1 / (3 e^1) = 1/3$$. Only differences between scores matter.

</details>

<details><summary>A model says p = 0.9 and the true answer is no. In which direction does the weight of a positive input move?</summary>

Here $$p - y = 0.9 - 0 = 0.9$$, so the step takes $$\eta \times 0.9 \times x$$ away from the weight. It goes down, and the next prediction for this case is lower.

</details>

Next: one line is not always enough. [Evidence, Neighbours and Questions](history-evidence-neighbours-and-trees.md) tells of three more ways to learn. They begin with an essay that was found after its author's death.

