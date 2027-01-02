---
title: "The Best Line: Learning Before Computers"
description: "How a lost planet, the heights of 928 children and a thesis about motorways gave us least squares, regression, the sigmoid and the softmax of today."
date: 2026-10-21
tags: [history, machine-learning, statistics]
series: "How AI Got Here"
series_part: 2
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

{{SK:h4_springs|The ruler is the model and each spring is an error. The dots stay in place and the springs run straight up and down, because the error is measured in the answer, not along the line.}}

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

{{SCENE:ds_h4_ruler|A ruler and three points. On each error stands a real square, and the method makes the sum of their areas as small as it can. Start with the flat line, then press the other two and watch the squares shrink.}}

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

{{FIG:h4_galton|Each dot is a group of children whose parents have about the same height, and a bigger dot is a bigger group. The children follow a flatter line than their parents. The few at the top right do not follow it well: there are only 4 children in the last group.}}

> [!WARNING] A common mistake
> "Something pulls the family back to the average." No force is needed. We turned the question round, from child to parents, and the slope was 0.326: tall children also have less extreme parents. An extreme result is partly luck, and luck is not passed on. A team that wins every match in May will, on average, win fewer in June, even if nothing about the team has changed.

<figure class="narrow"><img src="/img/writings/history/img-galton.jpg" alt="A black-and-white photograph of Francis Galton as a young man, seated, in a dark coat" loading="lazy" /><figcaption>Francis Galton in the 1850s. Public domain, via Wikimedia Commons.</figcaption></figure>

## 1958: from a line to a probability

Will this loan be repaid? Is this e-mail spam? The answer is yes or no. A line can return 1.7 or $$-3$$, and neither is a probability.

The curve that repairs this is older than the problem. In the 1830s and 1840s, the Belgian Pierre-François Verhulst used an S-shaped curve for the growth of populations, and he named it **logistic**. In 1944 the physician Joseph Berkson proposed it for tests of how strong a drug or a poison is, and [coined the word "logit"](https://papers.tinbergen.nl/02119.pdf). In 1958 the statistician David Cox wrote the paper that is usually cited for [logistic regression](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x).

It works like a dimmer switch. A weighted sum far below zero means "almost surely no". Far above zero means "almost surely yes". Zero means 50-50.

{{SK:h4_dimmer|The sum can be any number. The curve turns it into a number between 0 and 1.}}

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

<!--PAGE
slug: history-evidence-neighbours-and-trees
title: "Evidence, Neighbours and Questions: Three More Ways to Learn"
description: "How an essay found after its author's death, an idea from prehistoric times and the game of twenty questions became naive Bayes, nearest neighbours and decision trees."
-->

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

{{SCENE:ds_h4_near|A circle grows from the new flower until it holds k stored ones, and then they vote. Choose 1, 3 or 5 neighbours. With 5 the vote is a tie.}}

{{SK:h4_vote|The stored examples are the model, and the work happens when a question arrives.}}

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

{{SK:h4_tree|The worked example as a tree. The left box is pure, so it needs no more questions. The right box could ask another one.}}

The question took the impurity from 0.5 to 0.17. At each step, the tree tries cuts on every measurement and keeps the best. It does not plan ahead.

### Where one tree fails

We grew a tree on 3,681 real e-mails and tested it on 920 others. Its first question was about the dollar sign.

{{FIG:h4_depth|The same tree, grown deeper and deeper. On its own examples it gets almost perfect. On new e-mails it stops getting better near 71 leaves, and then it gets worse.}}

> [!DEFINITION] Overfitting
> A model overfits when it learns the accidents of its examples and not only the pattern. It does well on what it has seen, and badly on what is new.

With 266 leaves, the tree is wrong on 0.1% of its own examples and on 9.0% of the new ones. It has learned accidents of its own pile.

How do you choose the size, then? Not by looking at the curve of the test e-mails, as we just did, because then the test is no longer a test. You take turns inside the learning pile: learn on four fifths, check on the last fifth, five times. This is called **cross-validation**. Here the turns chose a depth of 8 questions, the same tree with 71 leaves.

There is a second weakness: change a few examples, and you can get a very different tree. Breiman would later turn that into a strength.

## Old methods, one pile of e-mails

The e-mails come from [Spambase](https://archive.ics.uci.edu/dataset/94/spambase): 4,601 e-mails from a laboratory of Hewlett-Packard, with 57 measurements each. We wrote naive Bayes, nearest neighbours and the [logistic regression of the page before](classical-machine-learning.md#1958-from-a-line-to-a-probability) from scratch. They used the same split as the tree. For the distances, all measurements were first brought to one scale.

[![Terminal: logistic regression 94.3%, nearest neighbours 93.2%, naive Bayes 86.1% right](/img/writings/history/h4_spam-run.png)](/img/writings/history/h4_spam-run.png)

{{FIG:h4_spam|Each method sorts the same 920 e-mails. Naive Bayes saw less than the others: only whether each of 48 words is there or not.}}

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

<!--PAGE
slug: history-svms-forests-and-boosting
title: "Streets and Crowds: From Support Vectors to XGBoost"
description: "How a quarrel between two office neighbours, an ox at a cattle show and a gambler's trick became support vector machines, random forests and XGBoost, and who wins on tables today."
-->

In 1991 Isabelle Guyon worked at Bell Labs in America and shared an office with Vladimir Vapnik. She worked with neural networks. He had an algorithm from the 1960s. She remembers "heated discussions" about which one was better. Then her husband, Bernhard Boser, had three months left before they moved to Berkeley, and he decided to program Vapnik's.

Neural networks could draw complicated borders, but they needed much care to train. A [single tree](history-evidence-neighbours-and-trees.md) was easy, but it learned accidents by heart. Two families of methods found a way out. One keeps its distance from the examples. The other asks a crowd.

> [!TIP] The whole idea in one minute
> A **support vector machine** draws the border with the widest empty street. A **random forest** lets many trees vote. **Boosting** lets each tree repair what the others left wrong, and on tables of data it became the method to beat.

## 1963 to 1992: the widest street

Many lines can separate two groups. Which one will make the fewest errors on new points? In the 1960s, in the Soviet Union, Vapnik and his colleagues chose the line with the most empty space on both sides.

{{SK:h4_street|Only the circled points matter. Move any other point a little, and the border stays where it is.}}

> [!DEFINITION] Support vector machine (SVM)
> A classifier that separates two classes with the border that has the widest margin, the gap to the nearest examples. Those nearest examples are the **support vectors**.

$$
\min_{\mathbf{w},\, b} \; \tfrac{1}{2} \lVert \mathbf{w} \rVert^2 \quad \text{subject to} \quad y_i \,(\mathbf{w} \cdot \mathbf{x}_i + b) \ge 1 \text{ for every } i
$$

$$\mathbf{x}_i$$ is example $$i$$, and its label $$y_i$$ is $$+1$$ or $$-1$$. The border is where $$\mathbf{w} \cdot \mathbf{x} + b = 0$$. The condition says: every example is on its own side, and not inside the street. 

The street is $$2 / \lVert \mathbf{w} \rVert$$ wide, so a small $$\lVert \mathbf{w} \rVert$$ means a wide street. Here $$\mathbf{w}$$ points straight across the street, and $$\lVert \mathbf{w} \rVert$$ is its length. For $$\mathbf{w} = (3, 4)$$ the length is 5, and the street is 0.4 wide.

A number line is enough to check it. Put one example of class $$-1$$ at 1 and one of class $$+1$$ at 3. The widest street is 2 wide, with the border at 2. So $$2 / |w| = 2$$ gives $$w = 1$$, and $$b = -2$$. Test both: $$-1 \times (1 - 2) = 1$$ and $$+1 \times (3 - 2) = 1$$. Both touch the edge, so both are support vectors.

### How the curves came in

The program of 1991 drew only straight borders. Vapnik wanted to add products of the inputs. Guyon proposed a trick from a 1964 Russian paper by Aizerman, Braverman and Rozonoer. Vapnik resisted, because those three came from a competing team at his old institute. The end of the story, in her words:

> "But Bernhard tried it anyways, and the SVMs were born!"
>
> Isabelle Guyon, [The Invention of Support Vector Machines](https://www.kdnuggets.com/2016/07/guyon-data-mining-history-svm-support-vector-machines.html), 2016

They published in 1992. In 1995 Corinna Cortes and Vapnik added the [soft margin](https://doi.org/10.1007/BF00994018), which lets points stand inside the street or on the wrong side, at a price. Without it, there is no answer at all when no border can separate the two classes.

<details><summary>The price as an equation</summary>

$$
\min_{\mathbf{w},\,b} \; \tfrac{1}{2} \lVert \mathbf{w} \rVert^2 + C \sum_i \max\big(0,\; 1 - y_i(\mathbf{w} \cdot \mathbf{x}_i + b)\big)
$$

$$C$$ is the price, chosen by a person. A point with $$y_i(\mathbf{w} \cdot \mathbf{x}_i + b) = 0.6$$ stands inside the street and costs $$0.4\,C$$. A point at $$-10$$ is far on the wrong side and costs $$11\,C$$. A small $$C$$ makes the border care less.

</details>

### The kernel trick

Put red points in the middle and blue points in a ring around them. No straight line can separate them. But give each point $$(x_1, x_2)$$ new numbers, its squares $$x_1^2$$ and $$x_2^2$$. Points near the middle get small numbers and the ring gets large ones, and now a straight cut works. The trick is that you never need to compute the new numbers:

$$
(\mathbf{a} \cdot \mathbf{b})^2 = \phi(\mathbf{a}) \cdot \phi(\mathbf{b}), \qquad \phi(\mathbf{x}) = \big(x_1^2,\; \sqrt{2}\,x_1 x_2,\; x_2^2\big)
$$

$$\mathbf{a}$$ and $$\mathbf{b}$$ are two points, and $$\phi$$ (phi) is the lift to three numbers. The left side is the **kernel**: one dot product in the plane, then a square. The right side is the dot product after the lift. 

{{SCENE:ds_h4_lift|120 points: one group in the middle and a ring around it. In the plane no straight line separates them. Press "Lifted", and each point rises by the sum of its two squares. Press "Cut", and one flat sheet is enough.}}

Why is a dot product enough? Because the finished SVM can be written with its support vectors only:

$$
f(\mathbf{x}) = b + \sum_{i \in S} \alpha_i \, y_i \, K(\mathbf{x}_i, \mathbf{x})
$$

$$S$$ is the set of support vectors, $$\alpha_i$$ is the weight that training gives to each, and the sign of $$f$$ is the answer. For straight borders $$K$$ is the plain dot product. In our example on the number line, both weights are 0.5. So $$f(x) = -2 - 0.5 \times 1 \times x + 0.5 \times 3 \times x = x - 2$$, as before. Train again with the kernel in the place of $$K$$, and the border can be curved.

Check the kernel with $$\mathbf{a} = (1, 2)$$ and $$\mathbf{b} = (3, 1)$$. The left side is $$(3 + 2)^2 = 25$$. The right side is $$1 \times 9 + 2.828 \times 4.243 + 4 \times 1 = 9 + 12 + 4 = 25$$.

[![Terminal: with the plain dot product 80 of 120 points are right, with the kernel 120 of 120](/img/writings/history/h4_kernel-run.png)](/img/writings/history/h4_kernel-run.png)

We trained a small SVM on 120 such points. With the plain dot product it got 80 right, which is what you get if you call every point blue. With the kernel it got all 120, and only 4 of them are support vectors.

{{FIG:h4_ring|The same 120 points twice. Left, the border that our SVM found, with the support vectors circled. Right, the same points after the lift (two of the three new numbers).}}

In the 1990s SVMs matched or beat many neural networks. But the standard method compares examples in pairs, so its cost grows fast with their number. And a person still had to choose what to measure.

## 1907: an ox and a crowd

Now the other idea. In 1906, at a show of cattle in Plymouth, visitors paid sixpence to guess what an ox would weigh after it was slaughtered and dressed. Francis Galton, then 84, borrowed the tickets. He had 787 that he could read.

<figure class="narrow"><img src="/img/writings/history/img-h4-vox.png" alt="A printed table from the journal Nature with the distribution of the 787 estimates of the weight of the ox" loading="lazy" /><figcaption>Galton's table in Nature, 7 March 1907. Public domain, scan from galton.org.</figcaption></figure>

{{FIG:h4_ox|Galton's numbers as a curve. Single guesses were far off: one in ten was more than 89 pounds too low. The guess in the middle was 9 pounds too high.}}

The guess in the middle was 1,207 pounds. The ox weighed 1,198. Galton called his note ["Vox Populi"](https://galton.org/essays/1900-1911/galton-1907-vox-populi.pdf), the voice of the people:

> "This result is, I think, more creditable to the trustworthiness of a democratic judgment than might have been expected."
>
> Francis Galton, Nature, 1907

In 2014 Kenneth Wallis checked [Galton's own papers](https://arxiv.org/abs/1410.3989) and found small slips. The middle guess was 1,208 and the ox weighed 1,197. The average of all the guesses was 1,197 too.

Why does it work? Each person is wrong in a different way, and when you combine them, many of the errors cancel. It fails when everybody makes the same error, or when most of them know too little. A model made of many smaller models is called an **ensemble**.

## 1995 to 2001: forests

How do you get a crowd of trees that are wrong in different ways? Breiman's first answer was **bagging**, in [1996](https://doi.org/10.1007/BF00058655): give each tree its own random sample of the examples. The sample is as large as the pile, and it is drawn **with replacement**. So some examples come twice, and about 37% do not come at all. 

A year before, Tin Kam Ho at Bell Labs had given each tree a random choice of the measurements. The paper called the result a [random decision forest](https://doi.org/10.1109/ICDAR.1995.598994). In 2001 Breiman joined both ideas in **random forests**, and named Ho's work and that of Yali Amit and Donald Geman as sources.

> [!PAPER] Breiman (2001), Random Forests · Abstract · page 1
> [![The random forests abstract, with combination of tree predictors, random selection of features to split each node and compare favorably to Adaboost highlighted](/img/writings/history/h-rf.png)](/img/writings/history/h-rf.png)
>
> **What it says:** random forests are "a combination of tree predictors". With "a random selection of features to split each node", the error rates "compare favorably to Adaboost".
>
> **What it means:**
>
> If all trees make the same error, a vote does not help. So each question may look at only a few random columns. That can make each tree a little worse, but the trees differ more. The forest is better when the second effect is the larger one.

We tried it on the [e-mails of the page before](history-evidence-neighbours-and-trees.md#old-methods-one-pile-of-e-mails), with 7 random columns out of 57 at each question. One tree of our forest alone is wrong on 11.0% of the new e-mails, on average. A hundred of them together are wrong on 5.1%.

## 1988 to 1997: can weak become strong?

Boosting began as a question of pure theory. In 1988 Michael Kearns and Leslie Valiant wrote about rules that are only a little better than chance. Say you can find one however the examples are weighted. Can you then build a rule that is almost perfect? In 1990 Robert Schapire [proved that you can](https://rob.schapire.net/papers/strengthofweak.pdf).

His first method was hard to use. With Yoav Freund he found a practical one, **AdaBoost**, presented in 1995 and published in full in 1997. Their paper opens with a picture, not with a formula:

> "A gambler, frustrated by persistent horse-racing losses and envious of his friends' winnings, decides to allow a group of his fellow gamblers to make bets on his behalf."
>
> Yoav Freund and Robert Schapire, [A Decision-Theoretic Generalization of On-Line Learning](https://cseweb.ucsd.edu/~yfreund/papers/adaboost.pdf), 1997, [Gödel Prize](https://sigact.org/prizes/g%C3%B6del/2003.html) 2003

Friends who do well get more money. AdaBoost does this with weak models. Each model gets a vote $$\alpha_t$$, and after each round every example gets a new weight $$D$$:

$$
\alpha_t = \tfrac{1}{2} \ln \frac{1 - \varepsilon_t}{\varepsilon_t}, \qquad D_{t+1}(i) = \frac{D_t(i)}{Z_t} \times \begin{cases} e^{-\alpha_t} & \text{right} \\ e^{\alpha_t} & \text{wrong} \end{cases}
$$

$$\varepsilon_t$$ is the error of weak model number $$t$$, counted with the current weights of the examples. A model with 20% errors gets the vote $$0.5 \times \ln 4 = 0.69$$. One with 40% gets 0.20. A model that is right half of the time gets 0, because it is no help in this round. $$Z_t$$ only makes the new weights add up to 1.

With 20% errors, $$e^{0.69} = 2$$. Before dividing by $$Z_t$$, a wrong example counts double and a right one half. The wrong 20% then weigh $$0.2 \times 2 = 0.4$$ and the right 80% weigh $$0.8 \times 0.5 = 0.4$$. So in the next round the old mistakes are half of the whole task. 

At the end, each model says $$+1$$ or $$-1$$, times its vote. The sign of the sum is the answer: $$0.69 - 0.20 = 0.49$$ means $$+1$$.

{{SK:h4_teams|The two ways to build a team. A forest needs trees that differ. Boosting needs trees that listen to the errors before them.}}

## 1999 to 2001: boosting is walking downhill

Why did AdaBoost work so well? Breiman and others noticed that it makes a loss smaller, step by step. In a report of 1999, published in 2001, Jerome Friedman turned this into a general recipe, [gradient boosting](https://doi.org/10.1214/aos/1013203451).

Think of golf. The second shot does not start again from the tee. It aims at what is left.

$$
F_m(x) = F_{m-1}(x) + \nu \, h_m(x)
$$

$$F_{m-1}(x)$$ is the prediction after $$m - 1$$ trees. $$h_m$$ is a new small tree, trained on what is still wrong. For squared errors that is the **residual**, $$y - F_{m-1}(x)$$, and it points in the direction that lowers the loss fastest. For yes-or-no answers, $$F$$ is the score before the sigmoid, and what is left is $$y - p$$. Spam with $$p = 0.8$$ leaves 0.2. 

This direction is the (negative) **gradient** of the loss, up to a constant factor, and it gives the method its name. $$\nu$$ (nu) is the step size, often 0.1.

A house was sold for 300 thousand. The first guess is the average price, 250, so 50 is left. A small tree puts this house in a leaf with similar houses, and their average miss is 40. The new prediction is $$250 + 0.1 \times 40 = 254$$. Now 46 is left for the next tree.

[![Terminal: one tree, a random forest, AdaBoost and gradient boosting on the same e-mails](/img/writings/history/h4_trees-run.png)](/img/writings/history/h4_trees-run.png)

{{FIG:h4_many|Three ways to use many trees. Gradient boosting starts badly, because its first small step changes almost nothing, and it ends best here.}}

The best single tree had 7.8% errors. All three teams end near 5%. Gradient boosting ends 0.4 points ahead of the forest. That is 4 e-mails of 920, so there is no clear winner.

## 2014 to 2016: XGBoost

Tianqi Chen, at the University of Washington, studied boosted trees and found no program that did what he needed. So he [wrote one](https://web.archive.org/web/2016/https://homes.cs.washington.edu/~tqchen/2016/03/10/story-and-lessons-behind-the-evolution-of-xgboost.html).

In 2014 a small group, with physicists of the ATLAS experiment at CERN and Isabelle Guyon, held a [public competition](https://proceedings.mlr.press/v42/cowa14.pdf) on the site Kaggle. The task was to find traces of the Higgs boson in simulated data. Chen entered with his program, and for a time it led the public ranking. A friend helped to connect it to Python, and it spread fast.

> [!PAPER] Chen and Guestrin (2016), XGBoost: A Scalable Tree Boosting System · Abstract · page 1
> [![The XGBoost abstract, with scalable end-to-end tree boosting system called XGBoost and scales beyond billions of examples highlighted](/img/writings/history/h-xgb-abs.png)](/img/writings/history/h-xgb-abs.png)
>
> **What it says:** the paper describes "a scalable end-to-end tree boosting system called XGBoost" that "scales beyond billions of examples".
>
> **What it means:**
>
> Most of the mathematics was known, and the paper says so. What was new was speed: smart use of memory, many processors, and a rule for missing values.

XGBoost also makes complicated trees pay:

$$
\mathcal{L} = \sum_{i} l(y_i, \hat{y}_i) + \sum_{k} \Big( \gamma T_k + \tfrac{1}{2} \lambda \lVert w_k \rVert^2 \Big)
$$

The first sum is the usual loss $$l$$ between the true answer $$y_i$$ and the prediction $$\hat{y}_i$$. The second sum runs over the trees. Tree $$k$$ has $$T_k$$ leaves with the values $$w_k$$. Each leaf costs $$\gamma$$ (gamma), and large values cost more through $$\lambda$$ (lambda).

Say a split lowers the rest of the sum by 0.8 and adds one leaf. If $$\gamma = 1$$, the total changes by $$-0.8 + 1 = +0.2$$, so the split is not worth it. If $$\gamma = 0.5$$, it changes by $$-0.3$$, and the split stays.

<details><summary>Where does such a number come from?</summary>

Each example gives two numbers: the slope of its loss (first derivative) and the curve of its loss (second derivative). Add them up in each leaf, and call the sums $$G$$ and $$H$$. Near the present prediction, the loss is almost a parabola with this slope and curve. The lowest point of the parabola gives the value of a leaf, and the gain of a split into left ($$L$$) and right ($$R$$):

$$
w^{*} = -\frac{G}{H + \lambda}, \qquad \text{gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma
$$

Take $$G_L = -2$$, $$G_R = 2$$, $$H_L = H_R = 1$$ and $$\lambda = \gamma = 1$$. The leaves get the values $$2/2 = 1$$ and $$-2/2 = -1$$. The gain is $$\tfrac{1}{2}(2 + 2 - 0) - 1 = 1$$. So the split is worth it. (This is the formula of the paper. The program leaves out the factor one half, so its numbers differ.)

</details>

> [!PAPER] Chen and Guestrin (2016), XGBoost · §1 · page 1
> [![The XGBoost introduction, with Among the 29 challenge winning solutions published at Kaggle's blog during 2015, 17 solutions used XGBoost highlighted](/img/writings/history/h-xgb-kaggle.png)](/img/writings/history/h-xgb-kaggle.png)
>
> **What it says:** "Among the 29 challenge winning solutions" on Kaggle's blog in 2015, "17 solutions used XGBoost".
>
> **What it means:**
>
> Many teams try everything they know on the same data. The next most popular method, deep networks, was in 11 of the 29. Some winners used both.

[LightGBM](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) from Microsoft came out in October 2016 and [CatBoost](https://arxiv.org/abs/1706.09516) from Yandex in July 2017, with the same core and new ideas of their own.

## Who wins on tables now?

In the 2010s deep networks took over images, sound and text. There, neighbours matter: a pixel belongs with the pixel next to it. In a table of customers you can swap two columns and lose nothing.

> [!PAPER] Grinsztajn, Oyallon and Varoquaux (2022), Why do tree-based models still outperform deep learning on typical tabular data? · Abstract · page 1
> [![The abstract of the tabular benchmark paper, with 45 datasets and tree-based models remain state-of-the-art on medium-sized data highlighted](/img/writings/history/h-tabular.png)](/img/writings/history/h-tabular.png)
>
> **What it says:** on "45 datasets", "tree-based models remain state-of-the-art on medium-sized data" of about 10,000 rows, "even without accounting for their superior speed".
>
> **What it means:**
>
> The authors gave every method a large and fair search for good settings. They name reasons. Useless columns hurt trees less than networks. And trees can learn sudden jumps, such as a rule that changes at an exact age.

That was 2022. Since then the lead has become smaller.

- In January 2025 *Nature* published [TabPFN](https://www.nature.com/articles/s41586-024-08328-6). It is a Transformer trained on millions of made-up tables, and it reads your table as its context. On test tables with up to 10,000 rows and 500 columns, its authors report better results than all earlier methods.
- In 2025 [TabArena](https://arxiv.org/abs/2506.16791), a public test that is kept up to date, called boosted trees "still strong contenders". It found that deep networks "have caught up" when they get more time and are combined.
- On 1 December 2026 the makers of TabPFN [announced version 4](https://docs.priorlabs.ai/changelog/tabpfn-4.md), which they say can read up to 10 million rows. That is their own claim.

TabArena's best scores came from mixing different kinds of models.

> [!NOTE] A thought
> On tables, the winner depends on the size of the table, the time for tuning and the way you mix. Trees and networks now often work in one team. We would not ask "which method is best?" first. We would ask "how will I notice that it is wrong?", because that question does not go out of date.

> [!TAKEAWAYS]
> - An SVM draws the border with the widest street, and only the support vectors hold it. The kernel trick gives it curved borders.
> - A crowd can beat its members when each is fairly good and they are wrong in different ways. That is why a forest makes its trees random.
> - Boosting adds small trees one after the other, and each aims at the errors that are left. XGBoost made this fast.
> - On tables, boosted trees led for years. By the end of 2026, networks trained on made-up tables compete with them.

## Check yourself

<details><summary>You remove an example on its correct side, far from the street. What happens to the border of an SVM?</summary>

Nothing. The border depends only on the support vectors: the examples at the edge, and with a soft margin also those inside the street or on the wrong side.

</details>

<details><summary>Why does a random forest hide columns from its trees?</summary>

If every tree sees everything, most of them ask the same first questions and make the same errors. A vote cannot remove an error that all share. Hidden columns make the trees differ.

</details>

<details><summary>What is the difference between a forest and boosting?</summary>

In a forest, the trees are built independently and then vote. In boosting, each tree is built after the others and aims at what they left wrong.

</details>

Key papers: [Breiman, Random Forests (2001)](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf), [Cortes and Vapnik (1995)](https://doi.org/10.1007/BF00994018), [Friedman (2001)](https://doi.org/10.1214/aos/1013203451), [Chen and Guestrin, XGBoost (2016)](https://arxiv.org/abs/1603.02754), [Grinsztajn et al. (2022)](https://arxiv.org/abs/2207.08815).

Next: everything so far had examples with answers. What if nobody knows the right answer, and all you get is "better" or "worse"? [Cats, Maps and Matchboxes](reinforcement-learning-history.md) begins in 1898, with a hungry cat in a box.

