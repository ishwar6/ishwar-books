---
title: "Evidence, Neighbours and Questions: Three More Ways to Learn"
description: "How an essay found after its author's death, an idea from prehistoric times and the game of twenty questions became naive Bayes, nearest neighbours and decision trees."
date: 2027-01-01
tags: [history, machine-learning, statistics]
series: "How AI Got Here"
series_part: 16
motif: grid
accent: "#5fd4b0"
---

Thomas Bayes was a minister and a mathematician. After his death, his friend Richard Price looked through his papers and found an essay. Price sent it to the Royal Society in London, where it was [read on 23 December 1763](https://www.york.ac.uk/depts/maths/histstat/essay.pdf). It asked a question that still sounds modern. You have seen something happen a few times, and fail a few times. What can you say about its chance?

The [lines of the page before](classical-machine-learning.md) are one way to learn from examples. This page tells three others: add up the evidence, ask the most similar cases, and play twenty questions. At the end, they all sort the same pile of e-mails.

> [!TIP] The whole idea in one minute
> **Naive Bayes** counts how often each sign appears in each class, and multiplies. **Nearest neighbours** copies the answer of the most similar examples. A **decision tree** asks a few good yes-or-no questions, and it finds the questions by itself.

## 1763 to 2002: add up the evidence

In today's form, the rule says how to change a belief when evidence arrives:

$$
P(A \mid B) = \frac{P(B \mid A)\, P(A)}{P(B)}
$$

$$P(A)$$ is the belief before, for example "this e-mail is spam". $$P(B \mid A)$$ says how often the evidence $$B$$ appears when $$A$$ is true, for example "spam contains *free*". $$P(B)$$ says how often it appears at all. $$P(A \mid B)$$ is the belief after.

> [!WARNING] A common mistake
> "*Free* is in half of all spam, so an e-mail with *free* is spam with 50%." These are two different questions. The second one also needs to know how common spam is, and how often good mail says *free*.

**Naive Bayes** uses the rule for many words at once. It takes one bold step: it treats the words as independent of each other, once you know the class. That is false, because "free" and "offer" like to travel together. It makes the sum easy:

$$
P(\text{spam} \mid \text{e-mail}) \propto P(\text{spam}) \prod_{i=1}^{n} f_i, \qquad f_i = \begin{cases} q_i & \text{word } i \text{ is there} \\ 1 - q_i & \text{it is not} \end{cases}
$$

We have a list of $$n$$ words, and $$q_i$$ is the share of spam that contains word $$i$$. The sign $$\prod$$ means "multiply them all". The sign $$\propto$$ means "in proportion to": we compute the same product for "not spam", with its own shares, and compare. A word that is missing is evidence too. This version is called **Bernoulli** naive Bayes.

One repair is needed in practice. A word that never came in the spam pile would make the whole product 0. So you add 1 to each count and 2 to the number of e-mails, one for "there" and one for "not there".

Say 40% of all e-mails are spam. "Free" is in 50% of the spam and in 5% of the rest. "Meeting" is in 10% of the spam and in 30% of the rest. An e-mail contains both. Spam scores $$0.4 \times 0.5 \times 0.1 = 0.02$$. Not spam scores $$0.6 \times 0.05 \times 0.3 = 0.009$$. 

The chance of spam is $$0.02 / 0.029 = 0.69$$. Without the word "meeting" it is higher. Spam then scores $$0.4 \times 0.5 \times 0.9 = 0.18$$, the rest scores $$0.6 \times 0.05 \times 0.7 = 0.021$$, and the chance is 0.90.

In 1961 M. E. Maron used an early relative of this method to sort computer science abstracts by subject. He multiplied only the words that were there. On new abstracts with at least two useful words it was right for [44 of 85](https://www-nlpir.nist.gov/projects/irlib/pubs/mono91/mono91_text/04_094.txt), with 32 subjects to choose from.

In 1998 [researchers at Stanford and Microsoft](https://cdn.aaai.org/Workshops/1998/WS-98-05/WS98-05-009.pdf) tried it on junk e-mail. In 2002 the programmer Paul Graham made it popular. He had first spent six months writing rules by hand:

> "When I did try statistical analysis, I found immediately that it was much cleverer than I had been."
>
> Paul Graham, [A Plan for Spam](https://www.paulgraham.com/spam.html), 2002

That sentence holds the whole turn from rules to learning.

## 1951 to 1967: ask the neighbours

The next method multiplies nothing. To judge a new case, find the old case that looks most like it, and copy its answer. In 1951 Evelyn Fix and Joseph Hodges studied this at Berkeley, in a [report for the US Air Force](https://apps.dtic.mil/sti/pdfs/ADA800276.pdf).

Early in 1966 the student Peter Hart walked into the office of Thomas Cover, who had just begun to teach at Stanford. Hart and a colleague were using the rule, and he asked if anything could be proved about it. They met for two or three hours every afternoon. Cover saw how old the idea really was:

> "Of course the motivation for such a classification rule must go back to prehistoric times."
>
> Thomas Cover, [This Week's Citation Classic](https://gwern.net/doc/ai/nn/retrieval/1982-cover.pdf), 1982

> [!DEFINITION] k-nearest neighbours (k-NN)
> A method that finds the $$k$$ stored examples closest to a new one, and lets them vote with their answers.

"Close" needs a distance. The usual one is the straight line:

$$
d(\mathbf{a}, \mathbf{b}) = \sqrt{\sum_{j} (a_j - b_j)^2}
$$

$$\mathbf{a}$$ and $$\mathbf{b}$$ are two examples, and $$a_j$$ and $$b_j$$ are their values in measurement $$j$$.

A famous set of examples is the iris data: 150 flowers of three species, with four measurements each. Edgar Anderson collected them, and Ronald Fisher [published them in 1936](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x). The journal was called *Annals of Eugenics*, a reminder of where much of early statistics lived.

<figure class="narrow"><img src="/img/writings/history/img-h4-versicolor.jpg" alt="A purple iris flower with yellow and white marks" loading="lazy" /><figcaption>Iris versicolor, one of the three species. Photo: Dlanglois, CC BY-SA 3.0, via Wikimedia Commons.</figcaption></figure>

<figure><img src="/img/writings/history/img-iris.png" alt="A grid of scatter plots of the iris data set, with sepal length, sepal width, petal length and petal width plotted against each other and three colours for the three species" loading="lazy" /><figcaption>Every pair of the four measurements (red setosa, green versicolor, blue virginica). Setosa stands alone. The other two touch, and there even a good adviser is sometimes wrong. Plot by Indon, CC BY-SA 3.0, via Wikimedia Commons.</figcaption></figure>

Say a new flower has a petal 4.6 cm long and 1.6 cm wide. We have five stored flowers from the data, and we use $$k = 3$$:

| Stored flower | Length, width | Distance to the new one |
|---|---|---|
| A, versicolor | 4.5, 1.5 | $$\sqrt{0.01 + 0.01} = 0.14$$ |
| B, versicolor | 4.7, 1.4 | $$\sqrt{0.01 + 0.04} = 0.22$$ |
| C, virginica | 4.8, 1.8 | $$\sqrt{0.04 + 0.04} = 0.28$$ |
| D, virginica | 5.1, 1.9 | $$\sqrt{0.25 + 0.09} = 0.58$$ |
| E, setosa | 1.4, 0.2 | $$\sqrt{10.24 + 1.96} = 3.49$$ |

A, B and C vote: two against one for versicolor. With $$k = 5$$ it would be a tie, so the choice of $$k$$ matters. The units matter as well. If one measurement has much larger numbers than the others, it decides everything, so you first bring all of them to the same scale. The usual way: subtract the average of the column, then divide by its typical spread.

Change $$k$$ and watch the vote.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h4_near"></div><figcaption>A circle grows from the new flower until it holds k stored ones, and then they vote. Choose 1, 3 or 5 neighbours. With 5 the vote is a tie.</figcaption></figure>

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="A new flower marked with a question mark. Two of its three nearest neighbours are versicolor and one is virginica, so it is called versicolor."><circle class="sk-f0" cx="170" cy="160" r="105"/><path class="sk-l0" d="M136.5 60.1 C146.4 54.3, 159.6 52.8, 171.6 53.2 C183.7 53.6, 197.7 57.6, 208.7 62.5 C219.7 67.4, 229.1 74.2, 237.6 82.8 C246.1 91.4, 254.6 102.3, 259.7 114.1 C264.9 125.9, 267.9 140.6, 268.7 153.5 C269.4 166.4, 268 179.4, 264.4 191.5 C260.8 203.6, 254.1 216.4, 246.9 226.3 C239.6 236.2, 231.2 244.7, 220.9 251.1 C210.7 257.5, 197.1 262.5, 185.1 264.6 C173.1 266.8, 160.7 266.7, 149.2 264.1 C137.6 261.5, 125.8 255.9, 116 249.1 C106.1 242.2, 97.3 233.2, 90.3 222.8 C83.2 212.5, 76.8 199.2, 73.7 186.7 C70.5 174.2, 69.8 160.4, 71.3 147.7 C72.8 134.9, 77.1 121.2, 82.8 110 C88.4 98.9, 95.7 89, 105 80.8 C114.3 72.5, 132.5 63.7, 138.6 60.4 C144.7 57, 141 59.2, 141.4 60.9 M151.8 55.7 C162.7 52.2, 176.3 54.4, 188.4 56.6 C200.5 58.9, 213.8 62.4, 224.2 69.3 C234.5 76.3, 243.7 87.6, 250.4 98.4 C257.2 109.1, 261.9 121.7, 264.7 133.8 C267.6 145.8, 268.9 158.3, 267.7 170.7 C266.5 183.2, 262.7 196.8, 257.6 208.3 C252.5 219.8, 246 231.4, 237 239.7 C227.9 248, 214.7 253.6, 203.3 257.8 C191.8 262.1, 180.1 265, 168.1 265.2 C156.2 265.5, 142.3 263.7, 131.5 259.2 C120.7 254.7, 111.7 247, 103.4 238.2 C95.1 229.4, 87.2 217.8, 81.7 206.3 C76.3 194.9, 71.8 182.3, 70.7 169.3 C69.7 156.4, 72.1 140.7, 75.4 128.6 C78.7 116.5, 83.3 106.8, 90.7 96.7 C98.1 86.7, 109.3 75.2, 119.7 68.2 C130.1 61.2, 147.7 56.5, 153.1 55 C158.4 53.5, 151.4 57.3, 151.7 59.1"/><circle class="sk-f1" cx="120" cy="120" r="15"/><path class="sk-l1" d="M127.3 106.5 C129.9 107.9, 131.7 111.8, 132.9 114.6 C134 117.5, 135.1 120.6, 134.3 123.6 C133.6 126.5, 131.1 130.6, 128.2 132.6 C125.4 134.6, 120.5 136.2, 117.3 135.8 C114.1 135.3, 110.8 132.5, 109.1 130.1 C107.4 127.7, 107.1 124.3, 106.9 121.2 C106.6 118.1, 106.1 113.8, 107.6 111.2 C109.1 108.7, 112.5 106.4, 116 106 C119.6 105.6, 126.2 107.8, 128.7 108.8 C131.2 109.8, 131.2 111.9, 131.2 112.2 M123.5 105.9 C126.3 106.7, 129 110.1, 131 112.8 C133 115.6, 136.1 119.4, 135.6 122.3 C135.1 125.1, 130.5 127.9, 128.1 130 C125.7 132.2, 123.7 134.9, 121 135 C118.3 135.1, 114 132.8, 111.7 130.6 C109.5 128.4, 108.3 125.1, 107.7 122 C107 118.8, 106.5 114, 107.7 111.4 C108.9 108.8, 112.2 107.2, 115 106.3 C117.8 105.4, 123 106.3, 124.4 106 C125.8 105.6, 123.5 104.1, 123.2 104.2"/><circle class="sk-f1" cx="214" cy="110" r="15"/><path class="sk-l1" d="M216 95.1 C218.9 95.5, 223.2 97.4, 225.4 100 C227.6 102.5, 229.3 106.7, 229.2 110.1 C229.1 113.5, 226.7 117.7, 224.6 120.2 C222.6 122.7, 219.8 124.5, 216.7 125.2 C213.6 125.8, 208.7 125.7, 206 124.1 C203.4 122.6, 201.6 119.1, 200.8 116 C200.1 112.8, 200.6 108.4, 201.6 105.2 C202.6 102, 203.9 98.2, 206.9 96.6 C209.9 95, 217.1 95.6, 219.5 95.5 C221.9 95.4, 221.5 95.6, 221.3 96 M217.4 95.8 C220.4 96.5, 223.8 98.7, 225.7 101 C227.5 103.4, 228.7 106.8, 228.5 109.9 C228.2 113.1, 226.2 117.6, 224.1 119.9 C222.1 122.2, 219.1 123, 216.4 123.7 C213.7 124.4, 210.3 125.3, 208 124.2 C205.7 123.1, 203.8 120, 202.3 117 C200.8 114, 198.5 109.5, 198.9 106.3 C199.4 103, 202 99.4, 205.1 97.6 C208.1 95.7, 215.3 95.4, 217.1 95.2 C219 95, 216.5 96.5, 216.3 96.4"/><circle class="sk-f1" cx="56" cy="250" r="15"/><path class="sk-l1" d="M54.8 234.9 C57.6 234.4, 60.6 236.2, 62.9 238.2 C65.2 240.1, 67.8 243.4, 68.7 246.6 C69.6 249.7, 69.3 254.2, 68.2 257 C67 259.8, 64.5 262, 61.8 263.4 C59 264.7, 54.5 265.8, 51.5 264.9 C48.6 264.1, 45.4 260.8, 43.9 258.2 C42.4 255.7, 42 253, 42.4 249.7 C42.8 246.3, 44 240.8, 46.3 238.3 C48.6 235.8, 54.4 235.5, 56.2 234.7 C57.9 234, 56.9 233.4, 56.8 233.8 M55.9 232.9 C58.6 232.4, 62.6 233.7, 64.8 236.2 C67 238.6, 68.4 244.2, 68.9 247.6 C69.5 250.9, 69.4 253.3, 67.9 256.2 C66.3 259.2, 62.2 264, 59.7 265.4 C57.1 266.7, 54.8 265.3, 52.4 264.1 C50.1 263, 47.1 261.3, 45.4 258.6 C43.6 255.9, 41.7 251.2, 41.9 247.9 C42.1 244.7, 44.6 241.5, 46.7 239.3 C48.8 237.1, 52.7 235.3, 54.5 234.7 C56.3 234.1, 56.9 235.5, 57.3 235.7"/><circle class="sk-f1" cx="40" cy="70" r="15"/><path class="sk-l1" d="M35.7 56 C38.2 54.5, 41.4 54.4, 44 55.2 C46.6 56.1, 49.5 58.1, 51.3 61.1 C53.1 64.1, 55 69.6, 54.9 73.1 C54.7 76.7, 52.7 80.3, 50.5 82.6 C48.3 84.9, 44.6 86.9, 41.5 86.8 C38.5 86.6, 34.5 84, 32 82 C29.5 79.9, 27 77.4, 26.4 74.3 C25.9 71.2, 26.4 66.4, 28.5 63.2 C30.6 59.9, 36.7 56, 39.1 54.8 C41.4 53.5, 42.7 55.3, 42.6 55.7 M36.4 53.8 C39.2 52.6, 42.7 53, 45.7 54.9 C48.6 56.8, 53 61.8, 54.3 65.2 C55.6 68.7, 54.3 72.6, 53.3 75.6 C52.2 78.6, 50.5 81.4, 48.1 83.3 C45.7 85.1, 41.9 87.5, 39 87 C36.1 86.4, 32.7 82.9, 30.8 80 C28.8 77.1, 27.2 72.9, 27.2 69.8 C27.1 66.6, 28.9 63.9, 30.5 61.3 C32.2 58.8, 36.1 55.7, 37.2 54.7 C38.3 53.8, 37.1 55.4, 37 55.5"/><circle class="sk-f2" cx="210" cy="222" r="15"/><path class="sk-l2" d="M215.5 209.8 C218.4 210.7, 221.8 212.5, 223.1 215.2 C224.4 217.9, 224 223, 223.2 225.9 C222.5 228.8, 220.8 231, 218.4 232.7 C216 234.5, 212 236.6, 209 236.5 C206.1 236.4, 203.1 234.3, 200.9 232.1 C198.7 230, 196.2 226.6, 195.8 223.4 C195.4 220.2, 196.7 215.5, 198.4 212.9 C200 210.4, 202.4 208.4, 205.7 208 C208.9 207.6, 215.8 210, 218 210.6 C220.1 211.3, 218.9 212, 218.7 211.9 M206.3 208.6 C209.1 207.4, 213 206.4, 215.6 207.6 C218.3 208.8, 220.6 213.3, 222 215.9 C223.5 218.5, 224.8 220.6, 224.3 223.2 C223.8 225.8, 221.2 229.3, 219 231.5 C216.9 233.7, 214.4 236.4, 211.6 236.4 C208.9 236.5, 205.1 234.1, 202.5 231.9 C199.8 229.7, 196.5 225.8, 195.6 223.3 C194.8 220.7, 195.7 219, 197.4 216.5 C199.1 214.1, 204.5 210, 205.9 208.7 C207.4 207.5, 206.1 208.8, 206 209.2"/><circle class="sk-f2" cx="320" cy="90" r="15"/><path class="sk-l2" d="M322.5 76.6 C325.5 77.1, 329.6 79.1, 331.5 81.1 C333.4 83.1, 334.1 85.6, 333.9 88.5 C333.8 91.4, 332.6 95.9, 330.7 98.4 C328.7 101, 325 103.2, 322.2 103.7 C319.4 104.3, 316.6 103, 313.9 101.7 C311.2 100.3, 307.2 98.6, 305.9 95.8 C304.6 93, 305.2 87.5, 306.3 84.7 C307.4 81.9, 309.6 80.1, 312.6 78.8 C315.5 77.5, 321.9 77.2, 323.9 76.9 C325.9 76.6, 324.8 77.1, 324.7 77.1 M313 78.1 C315.3 76.4, 319.4 74.6, 322.2 75.2 C324.9 75.9, 327.3 79.5, 329.4 82.1 C331.5 84.6, 334.9 87.5, 334.9 90.5 C335 93.5, 332.1 98, 329.7 100.1 C327.4 102.2, 323.5 102.5, 320.9 103.1 C318.4 103.7, 316.6 105, 314.4 103.9 C312.2 102.7, 308.8 99.5, 307.7 96.1 C306.6 92.8, 307.2 86.7, 307.9 83.6 C308.5 80.5, 310.9 78.5, 311.5 77.5 C312.2 76.5, 311.4 77.6, 312 77.6"/><circle class="sk-f2" cx="350" cy="190" r="15"/><path class="sk-l2" d="M347 176.6 C349.6 176.1, 354.2 176, 356.9 177.4 C359.6 178.9, 362.6 182.3, 363.5 185.3 C364.3 188.3, 363.1 192.6, 362.1 195.3 C361.1 198.1, 359.9 200.4, 357.4 201.9 C355 203.4, 350.5 204.7, 347.5 204.4 C344.5 204.1, 341.3 202.5, 339.3 199.9 C337.3 197.3, 335.2 192.1, 335.3 188.9 C335.5 185.7, 337.9 182.6, 340.1 180.5 C342.2 178.4, 346.7 177.3, 348.3 176.4 C349.9 175.6, 349.9 175.4, 349.9 175.4 M354.6 177.9 C356.8 178.7, 359.6 180.3, 361.3 183.1 C362.9 186, 364.7 192, 364.4 194.9 C364.2 197.8, 362 199, 359.7 200.6 C357.3 202.2, 353.8 204.2, 350.4 204.4 C346.9 204.5, 341.2 203.7, 339 201.7 C336.8 199.7, 337.6 195.5, 337.3 192.3 C337.1 189.1, 336 185.4, 337.3 182.4 C338.6 179.5, 342.3 175.8, 345.3 174.8 C348.3 173.8, 353.6 176.2, 355.3 176.4 C357.1 176.7, 355.9 175.9, 355.7 176.3"/><circle class="sk-f2" cx="306" cy="262" r="15"/><path class="sk-l2" d="M299.9 247.6 C302.6 246.2, 306.9 247.8, 309.9 249 C312.9 250.1, 316.1 251.9, 317.9 254.4 C319.7 256.9, 321 260.6, 320.6 263.8 C320.3 266.9, 318.1 271.1, 315.9 273.1 C313.6 275.1, 310.4 275.8, 307.3 275.8 C304.2 275.8, 300 274.9, 297.4 273.1 C294.7 271.3, 292.3 268.2, 291.5 265.2 C290.6 262.2, 290.5 257.7, 292.2 255 C293.9 252.3, 299.5 250.3, 301.4 248.9 C303.4 247.6, 304.1 247, 304.1 247 M310.5 246.4 C313.6 247.1, 316.7 250.8, 318.2 253.3 C319.7 255.8, 319.6 258.2, 319.5 261.4 C319.5 264.6, 319.9 270.4, 317.9 272.8 C315.9 275.1, 311.2 275.1, 307.8 275.4 C304.3 275.6, 299.4 275.6, 297.1 274.1 C294.8 272.5, 294.4 269, 293.8 266 C293.2 262.9, 292.5 258.7, 293.7 255.7 C294.8 252.7, 297.9 249.3, 300.6 247.9 C303.3 246.5, 308.4 247.5, 310.1 247.4 C311.8 247.3, 310.9 246.8, 310.9 247"/><circle class="sk-f3" cx="170" cy="160" r="21"/><path class="sk-l3" d="M178.1 140 C182 141.3, 186.4 146.6, 188.3 150.6 C190.3 154.5, 190.9 159.3, 189.8 163.7 C188.8 168.1, 185.6 174.2, 182 177.1 C178.4 179.9, 172.6 180.9, 168.3 180.7 C164.1 180.5, 159.5 178.7, 156.6 175.7 C153.8 172.6, 152.1 166.9, 151.3 162.4 C150.6 157.9, 150.2 152.3, 152.2 148.7 C154.2 145.1, 159 142.2, 163.6 141 C168.2 139.8, 176.5 140.5, 179.6 141.3 C182.8 142.1, 182.7 145.2, 182.5 145.6 M171.4 138.6 C175.4 138.7, 180.1 142.5, 183.4 145.5 C186.7 148.4, 190.9 152.4, 191.2 156.6 C191.5 160.7, 188 166.5, 185.2 170.6 C182.5 174.7, 178.7 179.8, 174.7 180.9 C170.7 182.1, 164.7 179.7, 161.1 177.5 C157.6 175.4, 155.5 172.1, 153.5 168.1 C151.6 164.2, 148.9 158, 149.6 153.8 C150.2 149.5, 154 145, 157.4 142.5 C160.8 140, 167.6 139.6, 169.9 138.9 C172.1 138.2, 170.9 137.7, 171 138.4"/><text class="sk-t sk-b" x="170" y="168.16" font-size="24" text-anchor="middle">?</text><path class="sk-l3" d="M168.4 138.4 C160.4 135.9, 152.3 133, 128.4 128.5 M171.1 138.5 C154.9 134.6, 140.4 132, 130.1 130.9"/><path class="sk-l3" d="M130.6 129.7 C132.5 128.7, 134.9 127.7, 142.1 126 M129.7 129.9 C135 128.1, 139.6 126.3, 142.5 125.8"/><path class="sk-l3" d="M130.1 129.3 C132.7 131, 134.4 133.2, 140 138.5 M129.9 129.6 C132.1 131.6, 133.8 133.8, 140 138.9"/><path class="sk-l3" d="M183.1 143.4 C187.7 140.1, 191 134.4, 202.9 126 M184 142.3 C188.4 137.2, 194.2 133.8, 204.3 124.1"/><path class="sk-l3" d="M204.2 124.1 C204.7 126.6, 203.5 128.8, 200.6 136.4 M205.1 123.8 C203.6 126.7, 202.8 129.8, 200.8 136.3"/><path class="sk-l3" d="M205.3 123.7 C202 124.2, 200.5 124.8, 192.4 125.6 M205.3 124.3 C201.8 125, 198.4 125.4, 192.3 126"/><path class="sk-l3" d="M183.7 176 C188.6 182.1, 190.6 189.3, 203.9 207.1 M183 178.1 C189.6 187, 194.7 193.9, 202.7 205.2"/><path class="sk-l3" d="M201.4 206.4 C199.1 205.6, 197.6 203.9, 189.9 200 M201.8 205.7 C198.2 204.4, 194.4 202.7, 190 199.9"/><path class="sk-l3" d="M202.6 206 C202 203.8, 202.7 201.1, 201.7 193.7 M201.9 206.2 C202.2 201.8, 201.8 197.4, 201.4 193.3"/><path class="sk-f1" d="M404 44L574 44Q586 44 586 56L586 92Q586 104 574 104L404 104Q392 104 392 92L392 56Q392 44 404 44Z"/><path class="sk-l1" d="M404.3 43 C439.9 43.7, 471.4 44.5, 575.5 44.2 M404.1 43.9 C464.8 43.7, 523.9 42.8, 573.9 44.6 M574 44 C584 46.1, 586.6 46.4, 585 58.2 M576.2 44.6 C581.2 46, 583.9 47.1, 585.2 53.7 M587.4 55.8 C585.5 68.5, 586.5 80.9, 585.5 93.6 M586.5 55 C585.5 70.2, 585.8 83.4, 586.9 92 M586 92 C587.6 99.7, 581.3 105.8, 575 102.4 M584.7 92.2 C584.4 99.1, 580.3 102.5, 572.9 103.7 M575.5 102.5 C536.8 104.7, 500.5 104, 406.1 105.8 M574.5 104.8 C523.3 102.5, 472.7 103.7, 404.3 104 M404 104 C394.7 104.2, 393.5 99.1, 389.9 94 M405.5 103.6 C394.6 106.3, 393.6 102.3, 390.8 93.8 M390.1 89.8 C393.1 83.5, 393.5 79.1, 390.8 58 M391.9 91.9 C393 82.2, 392.9 73.5, 393 55.5 M392 56 C391.8 47.1, 393.9 42.7, 403.5 43 M392.2 57.3 C390.8 50.1, 395 44.6, 405.8 42.9 M404 44 C404 44, 404 44, 404 44 M404 44 C404 44, 404 44, 404 44"/><text class="sk-t sk-b" x="489" y="80.8" font-size="20" text-anchor="middle">versicolor: 2</text><path class="sk-f2" d="M404 122L574 122Q586 122 586 134L586 170Q586 182 574 182L404 182Q392 182 392 170L392 134Q392 122 404 122Z"/><path class="sk-l2" d="M403.1 119.8 C437.3 122.5, 473 124.6, 572.4 120.5 M404.5 121.1 C467.9 122.7, 532.4 123.4, 574.4 122.4 M574 122 C582.3 123.6, 586.8 127.8, 585.4 133 M575.3 122.4 C582.7 120.7, 587.3 126.1, 585.6 136 M587.7 134.4 C587.8 147.1, 585.1 154.2, 583.9 171.6 M585.3 133.2 C585.6 146.4, 586.2 157.7, 585.6 169 M586 170 C585.2 176.1, 580.9 181.5, 575.2 182.3 M584.6 168.1 C586.8 178.7, 582.5 179.5, 575.1 181 M574 181.4 C532 184.3, 493.2 182.7, 406.1 179.9 M573.9 182.7 C517.6 181.5, 460.4 181.8, 403.4 182.2 M404 182 C395.2 180.3, 393.5 179.9, 393.1 171.5 M402.2 181.7 C395 183.5, 389.5 180.1, 392.2 169.5 M393.4 169 C391 158.3, 392.6 142.9, 391.2 132.1 M392.6 170.5 C391.3 156.6, 392.3 143.5, 392.6 134.4 M392 134 C392.2 125.6, 395 121.4, 405.2 122.9 M392.6 134.6 C390.6 126.9, 398.4 120.2, 404.2 123.6 M404 122 C404 122, 404 122, 404 122 M404 122 C404 122, 404 122, 404 122"/><text class="sk-t sk-b" x="489" y="158.8" font-size="20" text-anchor="middle">virginica: 1</text><path class="sk-l3 sk-thick" d="M485.8 189.1 C489 194, 486 204.9, 487.8 227.1 M488.9 188.4 C487.5 202.9, 487.7 218.1, 488.8 226.1"/><path class="sk-l3" d="M488.3 226 C486.2 224.4, 485.2 222.2, 481.7 214.6 M487.7 225.9 C486.9 223.4, 485.3 220.8, 481 214.8"/><path class="sk-l3" d="M487.9 225.6 C489.5 224.2, 491.1 220.8, 494 215.6 M487.8 226.4 C489.7 223.1, 491.1 220.8, 494.5 214.7"/><path class="sk-f3" d="M404 232L574 232Q586 232 586 244L586 280Q586 292 574 292L404 292Q392 292 392 280L392 244Q392 232 404 232Z"/><path class="sk-l3" d="M402.4 234.1 C435.9 231.4, 470.5 229.6, 573.3 232.2 M403.9 232.2 C448.1 232.5, 493.8 232.9, 574 231.3 M574 232 C580 231.6, 587.9 233.9, 586.9 243.3 M572 231.5 C583.3 232.5, 585.4 235.2, 587.4 242.9 M584.5 242.3 C587.5 253.4, 587.7 259.7, 586.2 281.5 M584.9 243.9 C587 256.5, 586 267.4, 586.7 279.5 M586 280 C584.4 288.4, 583.5 291.5, 575.7 291 M584 278.5 C586.1 290.1, 581.1 290.8, 573.8 293.3 M572.2 290.5 C517.2 291.7, 459.6 295.4, 406.1 291.9 M573.6 292.7 C526.7 291.1, 481.5 292.3, 403.9 292.7 M404 292 C397.4 291.3, 393.4 287.7, 392.8 279.5 M402.5 292 C396.7 290.4, 393.2 289.3, 392.8 280.2 M393.8 279.3 C392.3 270.9, 389.9 262.5, 392.7 244.1 M391 280.8 C392.7 271.6, 391.1 264.5, 393 243.4 M392 244 C393.9 237.8, 394.7 229.8, 403.4 231.8 M389.9 246.1 C390.1 237.3, 396.7 230.7, 402.9 229.6 M404 232 C404 232, 404 232, 404 232 M404 232 C404 232, 404 232, 404 232"/><text class="sk-t sk-b" x="489" y="268.8" font-size="20" text-anchor="middle">say: versicolor</text></svg><figcaption>The stored examples are the model, and the work happens when a question arrives.</figcaption></figure>

What did Cover and Hart prove? Some errors cannot be avoided, because two different things can look the same. Call that smallest possible error $$R^{*}$$. Let $$R$$ be the error that the single nearest neighbour comes to when the number of examples grows without end. With two classes:

$$
R^{*} \;\le\; R \;\le\; 2R^{*}(1 - R^{*})
$$

If the best possible method is wrong in 10% of the cases, the nearest neighbour is wrong in at most $$2 \times 0.1 \times 0.9 = 0.18$$, or 18%. That is never more than twice the best. It needs new cases that come from the same source as the old ones. The other catch is in the words "without end". With few examples there is no such promise.

Today this old rule has a new job. When a system searches documents by meaning, it turns each text into a list of numbers and [looks for the nearest ones](hnsw-from-the-ground-up.md).

## 1963 to 1984: twenty questions

In the 1970s, chemists could not keep up. Each year the American environment agency collected thousands of compounds that might be poisonous. A machine could break them into pieces and weigh the pieces. But only a trained chemist could read the result.

Leo Breiman had left his university post to work as a consultant. He had data on 30,000 compounds, and one question: does this one contain chlorine? The usual methods of statistics did not fit, because every compound gave a list of a different length. So he tried something else. He prepared 1,500 yes-or-no questions, and let the computer choose which to ask.

It was right for about 95% of the compounds. When he described the method to a friend, a well-known statistician, this was the [first thing he heard](https://doi.org/10.1214/ss/1009213726):

> "What's the model for the data?"
>
> quoted by Leo Breiman in Statistical Modeling: The Two Cultures, 2001

The friend wanted a theory of how the data came to be. Breiman had only a rule that predicted well.

In the game of twenty questions you ask "does it live in water?", then "is it bigger than a cat?". A tree model does the same with data, and it finds the questions by itself.

Breiman was not the first to build one. In 1963 James Morgan and John Sonquist [published a method called AID](https://pages.stat.wisc.edu/~loh/treeprogs/guide/LohISI14.pdf). It split people again and again into groups. Its weak point was when to stop. Breiman and Charles Stone found a better way: let the tree [grow too big, and then cut branches off](https://arxiv.org/abs/1101.0941). 

In 1984 they published the book *Classification and Regression Trees*, or **CART**, with Jerome Friedman and Richard Olshen. Ross Quinlan built a [related family](https://doi.org/10.1007/BF00116251). He described ID3 in 1979, after Donald Michie gave him a question about chess endgames, and C4.5 followed in 1993.

> [!DEFINITION] Decision tree
> A model that asks one question after another, such as "is the age above 40?". In CART every question has two answers, yes or no. Each answer leads down a branch. The last box, a **leaf**, gives the prediction.

What is a good question? One that makes the groups below it purer. CART measures this with the **Gini impurity**. Draw an item from a group at random, put it back, and draw again. Gini is the chance that the two belong to different classes.

$$
G = 1 - \sum_{k=1}^{K} p_k^2
$$

$$K$$ is the number of classes, and $$p_k$$ is the share of the group in class $$k$$. Each $$p_k^2$$ is the chance to draw class $$k$$ twice. If all items are the same, $$G = 0$$. With two classes, half and half, $$G = 0.5$$, and that is the worst.

Take ten e-mails: five spam, five not. At the top, $$G = 1 - (0.25 + 0.25) = 0.5$$. Ask: "does it contain *free*?" Four say yes, and all four are spam, so $$G = 0$$. Six say no: one spam and five not, so $$G = 1 - (1/36 + 25/36) = 0.28$$. Weigh the groups by size: $$0.4 \times 0 + 0.6 \times 0.28 = 0.17$$.

<figure class="fig sketch"><svg viewBox="0 0 600 372" role="img" aria-label="A decision tree with one question. Ten e-mails, five of them spam, impurity 0.5. Does it contain free? Yes: four, all spam, impurity 0. No: six, one spam and five not, impurity 0.28."><path class="sk-f3" d="M152 16L448 16Q460 16 460 28L460 78Q460 90 448 90L152 90Q140 90 140 78L140 28Q140 16 152 16Z"/><path class="sk-l3" d="M150.4 15 C212.6 17.8, 270.5 17.6, 446.7 15 M151.6 15.9 C254.7 18.6, 359.4 18.6, 447.9 15.4 M448 16 C455.1 14.6, 459.7 19.7, 460.5 29.7 M448.7 16.6 C458.4 15.5, 460.5 19.7, 460.7 30.2 M460 29.9 C460.7 45.3, 461.3 59.1, 459.6 80 M459.3 28.1 C458.9 41.9, 460.2 54.1, 460.4 78.9 M460 78 C458.6 85.7, 455.1 89.9, 446.7 92.2 M461.3 78.6 C458.9 84.7, 453.5 91, 445.7 87.7 M448.1 89.6 C340.7 92.3, 230.7 91, 153.6 90.9 M447.3 90.7 C376.6 89.1, 304.3 89.4, 152.7 89.9 M152 90 C145.6 91.8, 142 85.5, 138.3 76.6 M153.5 88.3 C144.5 92.1, 139 87.1, 142.3 79.2 M139.6 79.7 C142.1 59.7, 141.7 46.7, 140.4 29.3 M139.5 76.9 C139.2 58.7, 139.7 41.3, 140.3 28.6 M140 28 C140.7 21.7, 144.5 14.4, 153.3 14 M140.8 29.6 C141.5 19.3, 144.8 16.8, 153.6 17.7 M152 16 C152 16, 152 16, 152 16 M152 16 C152 16, 152 16, 152 16"/><text class="sk-t sk-b" x="300" y="47" font-size="20" text-anchor="middle">10 e-mails: 5 spam, 5 not</text><text class="sk-t" x="300" y="72.6" font-size="20" text-anchor="middle">impurity 0.5</text><text class="sk-t sk-b" x="300" y="132" font-size="22" text-anchor="middle">does it contain "free"?</text><path class="sk-l2 sk-thick" d="M236.9 147.9 C218.5 157.9, 203.6 170.9, 149.6 207.3 M235.8 145 C204 168.2, 171.2 192.1, 150.4 204.9"/><path class="sk-l2" d="M149.9 206.3 C151.5 203, 151.7 201.4, 155.6 193.9 M150.1 206.1 C152.1 201.1, 154.5 196.8, 155.6 194.4"/><path class="sk-l2" d="M149.4 205.9 C152.1 206.6, 155.3 206, 162.2 205.9 M150.2 205.9 C152.5 205.5, 155.5 205.5, 162.7 205.3"/><path class="sk-l1 sk-thick" d="M365.6 144.5 C382.4 158.6, 401.1 170.8, 449.2 206.3 M365 147 C384.7 160.3, 405 174.1, 449.6 206.3"/><path class="sk-l1" d="M450.1 206.6 C446.7 205.8, 444.5 206.1, 437.2 204.6 M449.7 206.1 C446.8 206.1, 443.4 205.5, 437 205.1"/><path class="sk-l1" d="M449.7 206.2 C448.9 203.3, 448.2 201.9, 445.4 194.6 M449.8 205.8 C448.5 202.9, 446.8 199.1, 444.9 194"/><text class="sk-t sk-c2 sk-b" x="150" y="172" font-size="20" text-anchor="middle">yes</text><text class="sk-t sk-c1 sk-b" x="452" y="172" font-size="20" text-anchor="middle">no</text><path class="sk-f2" d="M40 214L256 214Q268 214 268 226L268 278Q268 290 256 290L40 290Q28 290 28 278L28 226Q28 214 40 214Z"/><path class="sk-l2" d="M38.1 213.5 C84.7 212.8, 124.7 216.1, 254.9 213.5 M39.9 214.7 C103.8 216.8, 169.3 216.8, 256.8 213.6 M256 214 C264.4 213.5, 269.7 219.5, 266.8 227.2 M255.1 213 C266.3 215.5, 266.5 219.8, 266.8 227.9 M270.1 227.6 C266.5 238.8, 267.7 246.8, 269.4 279.9 M267.6 225.1 C267.5 243.4, 267.9 260.6, 267.6 278.7 M268 278 C267.5 287.5, 264.3 292, 255.5 292.2 M268.3 277.1 C268.3 285.9, 261.5 289.6, 253.9 287.9 M254.4 291.1 C184.6 289.9, 112.6 290.7, 41.9 290.3 M255.2 290.8 C194.4 291.9, 133.4 290.7, 40.7 290.6 M40 290 C33 291.5, 29.8 287.2, 26.9 277.4 M40.8 288.8 C30.5 291.6, 28.5 285.7, 30.1 277.8 M29.3 279.2 C30.7 263, 29.8 252.2, 26.7 226.4 M28.1 276.9 C28.2 259.9, 27 242.1, 27.5 226.1 M28 226 C27.2 219.2, 30.9 213, 40.4 212.1 M27.4 227 C28.5 219.1, 31.1 213.2, 40.6 214.9 M40 214 C40 214, 40 214, 40 214 M40 214 C40 214, 40 214, 40 214"/><text class="sk-t sk-b" x="148" y="246" font-size="20" text-anchor="middle">4 spam, 0 not</text><text class="sk-t" x="148" y="271.6" font-size="20" text-anchor="middle">impurity 0</text><path class="sk-f1" d="M344 214L560 214Q572 214 572 226L572 278Q572 290 560 290L344 290Q332 290 332 278L332 226Q332 214 344 214Z"/><path class="sk-l1" d="M344.8 212.5 C386.4 217.8, 430 214.5, 560.1 215.8 M344.3 214 C413.7 213, 481.7 212.5, 559.3 213.3 M560 214 C566.7 213, 573.9 218.5, 571.2 224 M558.3 212.7 C566.7 212.1, 573.8 215.8, 571.2 227.1 M570 228.2 C572.9 244.2, 570.4 260.6, 571.8 279.8 M572.6 225.3 C572.8 240.8, 573.3 255.4, 572.5 277.7 M572 278 C573.5 285.9, 567.9 289.7, 559.7 289.7 M572.2 279.4 C569.6 287.5, 567.7 288.6, 560.1 292.2 M560.8 291.8 C482.8 286.9, 407 287, 345.9 290.7 M560.6 290.8 C491.1 290.9, 422 290.8, 343.9 290.7 M344 290 C337.5 289.5, 333.8 285.6, 334.1 276.9 M346 288.9 C334.9 290.8, 333.4 285.5, 330.4 280.5 M332.3 276 C332.5 267.6, 332.8 253.6, 331.1 226.9 M332.8 277.5 C332.9 264.9, 332.7 251.3, 331.1 226.9 M332 226 C331.6 219.7, 335.9 213.7, 346.1 214 M331.8 226.3 C332.4 218, 338.5 215.8, 343 212.7 M344 214 C344 214, 344 214, 344 214 M344 214 C344 214, 344 214, 344 214"/><text class="sk-t sk-b" x="452" y="246" font-size="20" text-anchor="middle">1 spam, 5 not</text><text class="sk-t" x="452" y="271.6" font-size="20" text-anchor="middle">impurity 0.28</text><text class="sk-t sk-c2 sk-b" x="148" y="334" font-size="22" text-anchor="middle">say: spam</text><text class="sk-t sk-c1 sk-b" x="452" y="334" font-size="22" text-anchor="middle">say: not spam</text></svg><figcaption>The worked example as a tree. The left box is pure, so it needs no more questions. The right box could ask another one.</figcaption></figure>

The question took the impurity from 0.5 to 0.17. At each step, the tree tries cuts on every measurement and keeps the best. It does not plan ahead.

### Where one tree fails

We grew a tree on 3,681 real e-mails and tested it on 920 others. Its first question was about the dollar sign.

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="Errors of one tree by number of leaves. On its own examples the error falls to 0.1 percent. On new ones it falls to 7.8 percent and rises again to 9.0."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="530" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0</text><line class="grid" x1="64" y1="222.0" x2="530" y2="222.0"/><text class="t-tick" x="56.0" y="226.0" text-anchor="end">5</text><line class="grid" x1="64" y1="174.0" x2="530" y2="174.0"/><text class="t-tick" x="56.0" y="178.0" text-anchor="end">10</text><line class="grid" x1="64" y1="126.0" x2="530" y2="126.0"/><text class="t-tick" x="56.0" y="130.0" text-anchor="end">15</text><line class="grid" x1="64" y1="78.0" x2="530" y2="78.0"/><text class="t-tick" x="56.0" y="82.0" text-anchor="end">20</text><line class="grid" x1="64" y1="30.0" x2="530" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">25</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">2</text><text class="t-tick" x="130.0" y="290.0" text-anchor="middle">4</text><text class="t-tick" x="256.0" y="290.0" text-anchor="middle">15</text><text class="t-tick" x="347.0" y="290.0" text-anchor="middle">39</text><text class="t-tick" x="404.1" y="290.0" text-anchor="middle">71</text><text class="t-tick" x="476.7" y="290.0" text-anchor="middle">152</text><text class="t-tick" x="530.0" y="290.0" text-anchor="middle">266</text><line class="axis" x1="64" y1="270" x2="530" y2="270"/><polyline class="l2" points="64.0,57.8 130.0,129.8 256.0,170.2 347.0,186.5 404.1,195.1 476.7,191.3 530.0,183.6"/><g class="mark"><title>new e-mails, 2: 22.1</title><circle class="s2 ring" cx="64.0" cy="57.8" r="5"/></g><g class="mark"><title>new e-mails, 4: 14.6</title><circle class="s2 ring" cx="130.0" cy="129.8" r="5"/></g><g class="mark"><title>new e-mails, 15: 10.4</title><circle class="s2 ring" cx="256.0" cy="170.2" r="5"/></g><g class="mark"><title>new e-mails, 39: 8.7</title><circle class="s2 ring" cx="347.0" cy="186.5" r="5"/></g><g class="mark"><title>new e-mails, 71: 7.8</title><circle class="s2 ring" cx="404.1" cy="195.1" r="5"/></g><g class="mark"><title>new e-mails, 152: 8.2</title><circle class="s2 ring" cx="476.7" cy="191.3" r="5"/></g><g class="mark"><title>new e-mails, 266: 9</title><circle class="s2 ring" cx="530.0" cy="183.6" r="5"/></g><polyline class="l1" points="64.0,76.1 130.0,143.3 256.0,183.6 347.0,204.7 404.1,227.8 476.7,247.9 530.0,269.0"/><g class="mark"><title>its own examples, 2: 20.2</title><circle class="s1 ring" cx="64.0" cy="76.1" r="5"/></g><g class="mark"><title>its own examples, 4: 13.2</title><circle class="s1 ring" cx="130.0" cy="143.3" r="5"/></g><g class="mark"><title>its own examples, 15: 9</title><circle class="s1 ring" cx="256.0" cy="183.6" r="5"/></g><g class="mark"><title>its own examples, 39: 6.8</title><circle class="s1 ring" cx="347.0" cy="204.7" r="5"/></g><g class="mark"><title>its own examples, 71: 4.4</title><circle class="s1 ring" cx="404.1" cy="227.8" r="5"/></g><g class="mark"><title>its own examples, 152: 2.3</title><circle class="s1 ring" cx="476.7" cy="247.9" r="5"/></g><g class="mark"><title>its own examples, 266: 0.1</title><circle class="s1 ring" cx="530.0" cy="269.0" r="5"/></g><line class="grid" x1="536.0" y1="183.6" x2="546.0" y2="183.6"/><rect class="s2" x="550.0" y="178.6" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="187.6" text-anchor="start">new e-mails: 9</text><line class="grid" x1="536.0" y1="269.0" x2="546.0" y2="269.0"/><rect class="s1" x="550.0" y="264.0" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="273.0" text-anchor="start">its own examples: 0.1</text><text class="t-tick" x="297.0" y="310.0" text-anchor="middle">leaves of the tree (log scale)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">errors, %</text></svg><figcaption>The same tree, grown deeper and deeper. On its own examples it gets almost perfect. On new e-mails it stops getting better near 71 leaves, and then it gets worse.</figcaption></figure>

> [!DEFINITION] Overfitting
> A model overfits when it learns the accidents of its examples and not only the pattern. It does well on what it has seen, and badly on what is new.

With 266 leaves, the tree is wrong on 0.1% of its own examples and on 9.0% of the new ones. It has learned accidents of its own pile.

How do you choose the size, then? Not by looking at the curve of the test e-mails, as we just did, because then the test is no longer a test. You take turns inside the learning pile: learn on four fifths, check on the last fifth, five times. This is called **cross-validation**. Here the turns chose a depth of 8 questions, the same tree with 71 leaves.

There is a second weakness: change a few examples, and you can get a very different tree. Breiman would later turn that into a strength.

## Old methods, one pile of e-mails

The e-mails come from [Spambase](https://archive.ics.uci.edu/dataset/94/spambase): 4,601 e-mails from a laboratory of Hewlett-Packard, with 57 measurements each. We wrote naive Bayes, nearest neighbours and the [logistic regression of the page before](classical-machine-learning.md#1958-from-a-line-to-a-probability) from scratch. They used the same split as the tree. For the distances, all measurements were first brought to one scale.

[![Terminal: logistic regression 94.3%, nearest neighbours 93.2%, naive Bayes 86.1% right](/img/writings/history/h4_spam-run.png)](/img/writings/history/h4_spam-run.png)

<figure class="fig"><svg viewBox="0 0 720 206" role="img" aria-label="Share of 920 test e-mails sorted correctly: always not spam 59.3%, naive Bayes 86.1%, nearest neighbours 93.2%, logistic regression 94.3%."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="250.0" y="39.0" text-anchor="end">always "not spam"</text><path class="s3" d="M262,20H483.52173913043475Q487.52173913043475,20 487.52173913043475,24V44Q487.52173913043475,48 483.52173913043475,48H262Z"/><text class="t-note" x="495.5" y="39.0" text-anchor="start">59.3%</text><text class="t-note" x="250.0" y="85.0" text-anchor="end">naive Bayes (48 words, yes or no)</text><path class="s1" d="M262,66H585.1304347826087Q589.1304347826087,66 589.1304347826087,70V90Q589.1304347826087,94 585.1304347826087,94H262Z"/><text class="t-note" x="597.1" y="85.0" text-anchor="start">86.1%</text><text class="t-note" x="250.0" y="131.0" text-anchor="end">nearest neighbours, k = 5</text><path class="s1" d="M262,112H611.9782608695652Q615.9782608695652,112 615.9782608695652,116V136Q615.9782608695652,140 611.9782608695652,140H262Z"/><text class="t-note" x="624.0" y="131.0" text-anchor="start">93.2%</text><text class="t-note" x="250.0" y="177.0" text-anchor="end">logistic regression</text><path class="s2" d="M262,158H616.5217391304348Q620.5217391304348,158 620.5217391304348,162V182Q620.5217391304348,186 616.5217391304348,186H262Z"/><text class="t-note" x="628.5" y="177.0" text-anchor="start">94.3%</text></svg><figcaption>Each method sorts the same 920 e-mails. Naive Bayes saw less than the others: only whether each of 48 words is there or not.</figcaption></figure>

Look at the signs of "not spam". The strongest is the word "george". The e-mails came from one office, and George worked there. In your mailbox that sign would probably mean nothing. A model learns the examples that it gets, not the world.

Look also at naive Bayes. It is more than 99% sure about 78% of the e-mails, and it is wrong on 7.4% of those. It counts words that travel together as separate evidence, so it is often too sure.

> [!NOTE] What this test does not show
> It is one pile of old e-mails and one random split. About nine right answers more or fewer move a score by one point, so do not read much into 93.2 against 94.3. Also, 97 of the 920 test e-mails have a twin with the same 57 numbers in the learning pile. (The texts may differ; we have only the numbers.) Without those, the neighbours get 92.5% and logistic regression 93.9%.

## What came of it, and what may come next

All three ideas are still at work. Trees became the parts of larger teams, which the next page describes. Nearest neighbours is how a system [finds documents by meaning](hnsw-from-the-ground-up.md). And the habit of a separate test pile is now the rule for every model.

"George" is still with us as well. A large model can also learn a sign that works only where the data came from. It is much harder to find there than in a list of 57 weights. How to notice this before the model meets the world is an open question.

> [!NOTE] A thought
> Breiman's friend asked for the model behind the data. Breiman asked if the prediction was good. Large language models are the biggest victory of Breiman's side so far. But now we ask them something like the friend's question: why did you say that? We think that this is the harder one.

> [!TAKEAWAYS]
> - Naive Bayes multiplies evidence as if words were independent. It is fast and useful, and often too sure.
> - Nearest neighbours copies similar cases. With endless examples, the single nearest one is wrong at most twice as often as the best possible method.
> - A decision tree keeps the question that lowers the impurity most. Grown too deep, it learns accidents.
> - Choose settings with cross-validation inside the learning pile, and keep the test pile for the end.

## Check yourself

<details><summary>Why did "george" become a sign of good e-mail, and why is that a problem?</summary>

The e-mails came from an office where George worked, so his name was mostly in real mail. In another office the word may mean nothing. The model still trusts it there, so you must test it on mail from that office.

</details>

<details><summary>A group has 3 spam and 1 not spam. What is its Gini impurity?</summary>

The shares are 0.75 and 0.25. So $$G = 1 - (0.5625 + 0.0625) = 0.375$$.

</details>

<details><summary>Why is the error on its own examples a bad way to judge a tree?</summary>

A tree can grow until almost every leaf is pure. Then it makes almost no errors on its own examples, and it has still learned accidents. Only examples that it has not seen show if it found the pattern.

</details>

<details><summary>You measure one thing in metres and another in millimetres. What goes wrong with nearest neighbours?</summary>

A difference of one metre counts as 1, and the same length in millimetres counts as 1,000. If both vary by similar lengths, the millimetres decide almost every distance. Bring both to the same scale first.

</details>

Next: one tree is easy to fool, but a crowd is not. [Streets and Crowds](history-svms-forests-and-boosting.md) tells how a quarrel in an office and an ox led to the methods that won on tables.

