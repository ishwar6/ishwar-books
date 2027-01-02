---
title: "The Quiet Years and the Return of Deep Learning"
description: "1990 to 2012: why deep networks would not learn, and how gaming chips, a million labelled photos and a computer in a bedroom changed that."
date: 2026-10-21
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 1
motif: timeline
accent: "#e0a96d"
---

In May 1997, in New York, Garry Kasparov lost a chess match to a machine. He was the world champion. IBM's computer **Deep Blue** won two games, lost one, and drew three.

It was a famous day for computers, but not for neural networks. Deep Blue did not learn from examples the way a network does. It checked 200 million positions a second and scored them with rules that engineers and chess masters had tuned.

<figure class="narrow"><img src="/img/writings/history/img-deepblue.jpg" alt="A tall black computer cabinet labelled Deep Blue, on display in a museum" loading="lazy" /><figcaption>Part of Deep Blue, on display at the Computer History Museum in California. Photo: Anton Chiang, CC BY 2.0, via Wikimedia Commons.</figcaption></figure>

The same year, Hochreiter and Schmidhuber published [the LSTM](history-teaching-a-network-to-remember.md). But neural networks were out of fashion, and for most researchers they stayed so until 2012. This page is about how they came back.

{{SK:h2_three|In short: the idea was old. Chips, photos and a few small repairs were new, and they met in 2012.}}

## The quiet years

In 1995, Corinna Cortes and Vladimir Vapnik of AT&T Bell Labs published the support-vector network, now called the **support vector machine**. It draws the border between two groups with the widest possible empty space around it. It also allows a few points on the wrong side, at a price. Decision trees, random forests and boosting grew up in the same years.

These methods needed less data and less computing, and their training was easier to control. They never went away. [Their story has its own page](classical-machine-learning.md).

Neural networks had one clear success, [reading handwritten digits](history-the-story-of-the-cnn.md). But a network with many layers was hard to train. Why?

## Why would a deep network not learn?

A network learns by sending its error backwards, from the last layer to the first. What travels back is the **gradient**: for each weight, it says how the error would change if the weight changed a little. Training then moves each weight in the better direction.

If the gradient is almost zero, a weight does not know where to go. This is the **vanishing gradient** problem. Each layer multiplies the signal by the slope of its activation function. In those years that function was often the **sigmoid**, an S-shaped curve that squeezes any number to between 0 and 1. Its slope is:

$$
\sigma'(z) = \sigma(z)\,\bigl(1 - \sigma(z)\bigr) \le \frac{1}{4}
$$

Here $$z$$ is the input of the neuron, $$\sigma(z)$$ is its output, and $$\sigma'(z)$$ is the slope. The slope is largest at $$z = 0$$, where the output is 0.5. Then it is $$0.5 \times 0.5 = 0.25$$.

So the slopes alone cut the signal to at most a quarter in each layer. Over seven layers they leave at most $$0.25^7 \approx 0.00006$$. The weights multiply the signal too. Large ones could make up for the loss, but the small start weights of those years made it worse. It is like a message whispered down a line of people, where each person speaks four times more softly.

Xavier Glorot and Yoshua Bengio studied this in 2010. They wanted to know why the standard method was "doing so poorly with deep neural networks". They found two suspects: the sigmoid, and the random weights that training starts from.

### Test it: the old recipe and the new one

We built one network, with eight hidden layers, and gave it the handwritten digits of the MNIST set. The old recipe uses sigmoids and the start weights that were common before 2010. The new recipe uses the repairs that this page describes below.

[![Terminal: test errors of the old and new recipes, gradient ratios, and the time of a matrix product](/img/writings/history/h2_return-run.png)](/img/writings/history/h2_return-run.png)

There are ten digits, so pure guessing gives about 90% errors. The old recipe never gets past guessing, and 60 times more data does not help it. Look at the last column. At the start of training, the first layer's gradient is about four millionths of the last hidden layer's. This number includes the weights, so it need not equal 0.00006. But it tells the same story: the first layers hardly get a signal.

{{FIG:return|The same eight-layer network. Data helps only after the signal can reach the first layers.}}

This test is small: 3,000 training steps, and one depth. It shows that this recipe failed on this deep network. It does not say which part of the recipe is to blame, or that shallow networks failed.

## 2006: one layer at a time

Geoffrey Hinton, in Toronto, did not give up on depth. In 2006, with Simon Osindero and Yee-Whye Teh, he published a way around the problem. Do not train all the layers at once. Train the first layer alone to model the images, without labels. Then freeze it, and train the next layer on its output.

After this **pre-training**, a last round of learning adjusts the whole stack. The signal does not have to start from nothing, because every layer already holds something useful.

The network made 1.25% errors on MNIST. The paper compared that with 1.4% for a support vector machine. Training took about a week. The gain was small, but a deep network could stand next to the favourite method of the time.

The method itself was soon replaced by simpler repairs. Its effect stayed. People began to say "deep learning", and more groups tried again.

## The chips: a detour through video games

The next help came from outside. A video game must compute the colour of millions of pixels, many times a second. Graphics cards do that by running the same small calculation on many numbers at once.

A neural network needs the same kind of work. Its main step is the multiplication of large tables of numbers, and thousands of the products can be done at the same time.

> [!DEFINITION] GPU
> A graphics processing unit: a chip with many small cores that do the same operation on many numbers in parallel. In 2007, NVIDIA released **CUDA**, which let programmers use these chips for more than graphics.

<figure><img src="/img/writings/history/img-gtx580.jpg" alt="An NVIDIA GeForce GTX 580 graphics card with its cooler removed, showing the GF110 chip on the circuit board" loading="lazy" /><figcaption>An NVIDIA GeForce GTX 580 with its cooler taken off. Two gaming cards of this kind trained AlexNet. Photo: Fritzchens Fritz, CC0, via Wikimedia Commons.</figcaption></figure>

In 2010, Dan Cireşan and colleagues in Lugano, Switzerland, trained a plain deep network on one gaming card. The card made training about 40 times faster than their computer's processor. The network made only 0.35% errors on MNIST, with ordinary backpropagation and no pre-training. In 2011 and 2012 their convolutional network, DanNet, won four image contests.

In our own test above, the GPU of a laptop multiplied two large tables 4 times faster than its CPU. The two numbers measure different things, so do not compare them. But the direction is the same.

## The photos: somebody has to label them

In 2006, Fei-Fei Li went against the common view. Others worked on better algorithms. She wanted better data: pictures for every noun in the English language.

The list of nouns already existed. **WordNet** is a dictionary that orders words by meaning: a husky is a dog, and a dog is an animal. Li's team searched the web for pictures of each word. Then people had to check every picture, and there were millions.

The team turned to Amazon Mechanical Turk, a website where people all over the world do small tasks for pay. The result, **ImageNet**, appeared in 2009. By 2014 it held 14,197,122 checked pictures in 21,841 groups.

From 2010, a yearly contest used a part of it: 1,000 groups and about 1.2 million training pictures. A program could name five groups for each test picture.

> [!DEFINITION] Top-5 error
> The share of test pictures where the right label is not among the program's five best guesses.

In 2010 the winner had 28.2% errors, and in 2011 it was 25.8%. Both used features designed by hand, with support vector machines on top. Progress had become slow.

## The repairs

Three small changes helped deep networks to learn.

**A new activation.** The ReLU is $$\max(0, z)$$: negative numbers become 0, and positive ones pass unchanged. Its slope for positive inputs is 1, not 0.25, so the signal does not fade there. The idea is older than its fame. In 2011, Glorot, Antoine Bordes and Bengio showed that it trains deep networks well without pre-training.

**Better start weights.** If the weights are too small, the signal dies. If they are too large, it explodes. Glorot and Bengio gave a rule in 2010 that keeps the signal steady. Our test uses a later version of it, from 2015.

<details><summary>How do we choose the start weights?</summary>

Kaiming He and colleagues gave this rule for the ReLU in 2015:

$$
\text{Var}(w) = \frac{2}{n}
$$

$$w$$ is a start weight, $$\text{Var}(w)$$ is how widely the weights are spread (the variance), and $$n$$ is the number of inputs of the neuron. Adding $$n$$ inputs makes the sum $$n$$ times more spread out, so we divide by $$n$$. The ReLU sets about half of the values to 0. That halves the average of the squares, so we multiply by 2. The rule assumes independent weights, and sums that are spread evenly around 0 before the ReLU.

For 256 inputs, the variance is $$2 / 256 \approx 0.0078$$, and the typical weight is its square root, about 0.088.

</details>

**Dropout.** A large network can learn its training pictures by heart. In 2012, Hinton and four colleagues switched off each hidden neuron with a chance of one half, for each training example. In use, all neurons work, and their outgoing weights are halved to keep the sums the same size. No neuron can rely on one helpful neighbour, so each must learn something useful by itself.

Watch the team change from example to example.

{{SCENE:ds_h2_team|A toy network in training. For each example a coin decides which hidden neurons work, so the team is always another one. Press "In use": now everybody works, and the outgoing links are half as strong.}}

> [!DEFINITION] Overfitting
> A model overfits when it does well on its training examples and much worse on new ones. It has learned the examples, not the rule.

{{SK:h2_dropout|In short: a different half of the team is absent for each example, so nobody can depend on one person.}}

In our test, dropout helped with 1,000 images. With 60,000 it did not: 2.7% errors against 2.3%. Do not read much into that small gap, because each setting used the better of two step sizes, and here they differed.

## 2012: a computer in a bedroom

At the University of Toronto, Hinton's student Ilya Sutskever believed that networks would get better with more data. ImageNet was the chance to test that. In 2011, he persuaded a fellow student, Alex Krizhevsky, who was very good at making GPUs run fast.

Krizhevsky had already written code for a convolutional network on GPUs. He extended it to two cards, and trained it in his bedroom at his parents' house. For a year, he changed settings and trained again. Each training took five to six days.

> "Ilya thought we should do it, Alex made it work, and I got the Nobel Prize."
>
> Geoffrey Hinton (Nobel Prize in Physics 2024), to the [Computer History Museum](https://computerhistory.org/blog/chm-releases-alexnet-source-code/), 2025

The network, later called **AlexNet**, had 60 million adjustable weights. It did not fit in the 3 GB of memory of one card, so each card held half.

> [!PAPER] Krizhevsky, Sutskever and Hinton (2012), ImageNet Classification with Deep Convolutional Neural Networks · Figure 2 · page 5
> [![Figure 2 of the AlexNet paper: the network drawn as two parallel stacks of boxes, five convolutional layers and three dense layers, split between two GPUs](/img/writings/history/h-alexnet-fig.png)](/img/writings/history/h-alexnet-fig.png)
>
> **What it says:** the architecture, "explicitly showing the delineation of responsibilities between the two GPUs". One GPU runs the top half of each layer and the other runs the bottom half, and "the GPUs communicate only at certain layers".
>
> **What it means:**
>
> The plan is the one that LeCun's group used for digits: convolutions that shrink the image, then dense layers that decide. The difference is size. The top of the figure is even cut off in the paper itself.

Where are the 60 million weights? We counted them from the sizes in the paper:

| Layers | What they do | Weights | Share |
|---|---|---|---|
| 5 convolutional | find patterns, anywhere in the picture | 2.3 million | 4% |
| 3 dense | combine the patterns into 1,000 labels | 58.6 million | 96% |

The part that sees is tiny, because each small detector is used at every position. The next page explains how.

The ReLU helped with speed. In a smaller test of the paper, a network with ReLUs reached 25% training error six times faster than one with tanh, another S-shaped curve. Dropout kept the two largest dense layers from overfitting.

### The result

{{FIG:ilsvrc2012|The six teams of the 2012 contest, without extra training data. Five used features designed by hand.}}

AlexNet's entry made 16.4% errors, and 15.3% with extra training data. The second team made 26.2%. In a contest where the winner had gained about 2 points the year before, this was a gap of ten.

These numbers come from several networks that vote together. One network alone made 18.2% errors, measured on the validation pictures.

Krizhevsky presented the work in Florence in October 2012. Many experts on computer vision were not convinced. Yann LeCun, who was there, called it a turning point. In the contest of 2013, the vast majority of entries used deep convolutional networks.

> "All of our experiments suggest that our results can be improved simply by waiting for faster GPUs and bigger datasets to become available."
>
> Krizhevsky, Sutskever and Hinton, [the AlexNet paper](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks), 2012

## What came of it, and what may come next

That sentence became a plan. Later pages tell how larger models, more data and more chips improved networks for language, [even with a law for how fast](history-the-transformer.md).

The three ingredients now sit in every AI lab. GPUs are made for AI first and games second. Pre-training came back in a new form: a language model first learns from text without labels, then adjusts to a task.

Some questions are still open:

- **Will more of the same be enough?** High-quality human text is limited, and large models have already read much of the public web.
- **Who does the labelling?** ImageNet rested on thousands of people who were paid for small tasks. AI still depends on such work.
- **What is out of fashion today?** Around 2005, few researchers would have bet on neural networks.

> [!NOTE] A thought
> No single person in this story had all the pieces. The chips came from games, the word list from linguists, and the learning rule from the 1980s. We think the lesson is not "wait for hardware". The people who had kept working on an unpopular idea were the ones ready to use the hardware when it came.

> [!TAKEAWAYS]
> - Deep sigmoid networks stood still because the error signal faded on its way to the first layers.
> - In 2006, training one layer at a time showed that depth could work.
> - Gaming GPUs, 1.2 million labelled photos, the ReLU and dropout came together in AlexNet in 2012.
> - AlexNet made 16.4% top-5 errors, and 15.3% with extra training data. The second team made 26.2%.

## Check yourself

<details><summary>Why did 60 times more data not help the old recipe in our test?</summary>

At the start, the first layers received almost no error signal. More examples do not repair that, because their signal fades in the same way.

</details>

<details><summary>A sigmoid neuron has output 0.9. What is its slope, and is that better or worse than 0.25?</summary>

The slope is 0.9 × 0.1 = 0.09. That is worse: a neuron that is almost fully on passes back even less of the signal.

</details>

<details><summary>What start variance does He's rule give for a ReLU neuron with 100 inputs?</summary>

2 / 100 = 0.02. The typical start weight is its square root, about 0.14.

</details>

<details><summary>When would you expect dropout to help most?</summary>

When the network is large and the examples are few. Then the network can learn them by heart, and dropout works against that. In our test it helped with 1,000 images.

</details>

**Next:** [How Machines Learned to See: the Story of the CNN](history-the-story-of-the-cnn.md). It starts with a cat, a black dot and the edge of a glass slide.

**References**

- [Cortes and Vapnik 1995](https://doi.org/10.1007/BF00994018)
- [Hinton, Osindero and Teh 2006](https://www.cs.toronto.edu/~hinton/absps/fastnc.pdf)
- [Glorot and Bengio 2010](https://proceedings.mlr.press/v9/glorot10a.html)
- [Glorot, Bordes and Bengio 2011](https://proceedings.mlr.press/v15/glorot11a.html)
- [Cireşan et al. 2010](https://arxiv.org/abs/1003.0358)
- [Hinton et al. 2012, dropout](https://arxiv.org/abs/1207.0580)
- [He et al. 2015, start weights](https://arxiv.org/abs/1502.01852)
- [the ImageNet challenge](https://arxiv.org/abs/1409.0575)
- [IBM on Deep Blue](https://www.ibm.com/history/deep-blue)
- [the DanNet contests](https://people.idsia.ch/~juergen/DanNet-triggers-deep-CNN-revolution-2011.html)
- [CHM on AlexNet](https://computerhistory.org/blog/chm-releases-alexnet-source-code/)

<!--PAGE
slug: history-the-story-of-the-cnn
title: "How Machines Learned to See: the Story of the CNN"
description: "From a cat's brain in 1958 to the Vision Transformer in 2020: simple cells, the Neocognitron, LeNet, AlexNet, VGG and ResNet, in time order."
-->
Baltimore, 1958, a basement room without windows. Two scientists, David Hubel and Torsten Wiesel, study how the brain sees. A cat under anaesthetic faces upwards. An instrument shines small spots into its eye, and a thin wire listens to one cell in its brain.

For three or four hours they get nowhere. The cell does not care about their spots. Then they push in a glass slide with a black dot.

> "... suddenly over the audiomonitor the cell went off like a machine gun."
>
> David Hubel (Nobel Prize in Physiology or Medicine 1981), [Nobel lecture](https://www.nobelprize.org/uploads/2018/06/hubel-lecture.pdf), 1981

The dot had nothing to do with it. The **edge of the glass** threw a thin straight shadow as it slid in. That line, at that angle, was what the cell wanted. This accident is where the story of machine vision starts.

{{SK:h2_slide|In short: they tested the dot, and the cell answered the edge.}}

## 1959 to 1962: cells that look for lines

Hubel and Wiesel spent the next years sorting the cells that they met. Two kinds matter here.

- A **simple cell** answers a line at one angle, in one place.
- A **complex cell** also wants one angle, but it accepts the line anywhere in a small area.

They proposed that the brain builds one from the other. Several simple cells with the same angle, at neighbouring places, feed one complex cell. If any of them sees the line, the complex cell answers.

Keep that pair in mind: first **find** the pattern, then **forgive** its exact place, so that it may move a little. Almost every network on this page repeats it. The two shared in the 1981 Nobel Prize in Physiology or Medicine for this work.

<figure class="narrow"><img src="/img/writings/history/h2-hubel.jpg" alt="David Hubel at a meeting in 1984" loading="lazy" /><figcaption>David Hubel at a medical meeting in Germany in June 1984, three years after the prize. Photo: Willy Pragher, Landesarchiv Baden-Württemberg, CC BY 4.0, via Wikimedia Commons.</figcaption></figure>

> [!NOTE]
> Hubel himself warned against a simple reading. In his Nobel lecture he said that these cells are best not thought of as "line detectors". How the brain puts their answers together was, in his words, "still a complete mystery".

## 1979: Fukushima builds it

Kunihiko Fukushima was an engineer at NHK, Japan's public broadcaster. As a boy after the war, he had built a radio and electric trains from scrap. NHK had formed a small group to study how the brain handles pictures and sound. Engineers, brain scientists and psychologists worked in it together.

His first network, the Cognitron, could learn patterns. But if a pattern moved a little, the network no longer knew it. So he went back to Hubel and Wiesel's two kinds of cells. In 1979 he described a new network, the **Neocognitron**, and in 1980 the paper appeared in English.

> [!PAPER] Fukushima (1980), Neocognitron: A Self-organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position · Abstract · page 193
> [![The abstract of the Neocognitron paper, with the sentences about shift in position, learning without a teacher and the hierarchy of Hubel and Wiesel highlighted](/img/writings/history/h2-fukushima.png)](/img/writings/history/h2-fukushima.png)
>
> **What it says:** the network recognises patterns "based on the geometrical similarity (Gestalt) of their shapes without affected by their positions". Its structure is "similar to the hierarchy model of the visual nervous system proposed by Hubel and Wiesel".
>
> **What it means:**
>
> S-cells find a small pattern, like simple cells. C-cells accept it at neighbouring places, like complex cells. Then the pair repeats: lines become corners, and corners become digits.

The network learned to tell the digits 0 to 4 apart. It did this without labels and without backpropagation: its cells competed, and the winners got stronger. That was also its limit. Nothing told the early layers which patterns would help the final answer.

## The idea in the middle: convolution

Before we go on, let us look at the step that all these networks share.

A cat in the top left of a photo is still a cat in the bottom right. A plain network has separate weights for every position, so it must learn "cat" again for each place. A **convolutional neural network** (CNN) learns small detectors and slides each one over the whole picture. The weights are the same at every position.

> [!DEFINITION] Convolution
> An operation that slides a small table of weights, the **kernel** or filter, over a picture. At each place it multiplies the kernel by the pixels under it and adds the results to one number.

Think of a small stencil that you move over a page. At each spot you write down how well the page matches it.

Try it by hand. Take a 3 by 3 kernel where each row is $$(-1, 0, 1)$$. Put it on a patch where every row is $$(0, 0, 1)$$: dark on the left, bright on the right. Each row gives $$0 \times (-1) + 0 \times 0 + 1 \times 1 = 1$$, so the output is 3.

Put it on a flat patch where every pixel is 1. Each row gives $$-1 + 0 + 1 = 0$$, so the output is 0. This kernel answers best where dark turns to bright from left to right. That makes it a detector of vertical edges, a little like a simple cell.

{{SK:h2_slideK|In short: one small detector, the same weights at every place, and a map of where it fits.}}

The map has two columns of 3, because the window sees the edge from two positions.

Now let the window slide.

{{SCENE:ds_h2_slide|The window of 3 by 3 slides over the picture, and every place gives one cell of the map above. Press "Edge moved": the tall columns move too, with the same nine weights. A picture that is bright everywhere gives a flat map.}}

In symbols, the same step looks like this:

$$
(I * K)(i, j) = \sum_{m} \sum_{n} I(i + m,\, j + n) \, K(m, n)
$$

$$I$$ is the picture, and $$I(i + m, j + n)$$ is the pixel at row $$i + m$$ and column $$j + n$$. $$K$$ is the kernel, and $$K(m, n)$$ is its weight at row $$m$$ and column $$n$$. The two sums run over all cells of the kernel. The result is one number for the place $$(i, j)$$.

Mathematicians call this exact form cross-correlation, because true convolution flips the kernel first. A network learns its kernel, so the difference does not matter.

The second half of the pair is **pooling**. The most common kind takes the largest answer in each small square of the map and drops the rest. (LeCun's first networks used a kind of average.) The network then knows that the edge is there, but not its exact pixel.

Sharing weights saves a great number of them. Connect a 28 by 28 picture to 128 neurons, and you need $$784 \times 128 + 128 = 100{,}480$$ numbers. Eight kernels of 7 by 7 need $$8 \times 49 + 8 = 400$$. The last term counts one extra number for each neuron or kernel, its **bias**, which is added to the sum.

## 1989: LeCun adds the teacher

Yann LeCun was at AT&T Bell Labs in New Jersey. The US Postal Service provided scanned zip codes, written by real people. LeCun's group took the sliding detectors and trained them with backpropagation, all layers together. Now the final error could shape even the first detectors.

One network had 98,442 connections, but only 2,578 different weights, because the connections shared them. It learned from 7,291 handwritten digits and 2,549 printed ones. On new characters it made 3.4% errors.

The paper from 1998 describes **LeNet-5**, the best known of these networks. A system built on this work read "several million checks per day" in banks. [The page on how learning came back](history-neural-networks-learn-again.md) tells more about backpropagation itself.

### Test it: what happens when the digit moves?

We trained two small networks on digits that sit in the middle of the picture. One is convolutional, and one is plain. Then we moved each test digit to the right, a place where no training digit had been.

[![Terminal: the convolutional network keeps its accuracy when digits move by up to 6 pixels, the plain network loses it](/img/writings/history/h2_eye-run.png)](/img/writings/history/h2_eye-run.png)

Six pixels to the right, the convolutional network still reads 92.1% of the digits. The plain one reads 12.6%, close to guessing. And the whole convolutional network has six times fewer weights: 16,778 against 101,770.

{{FIG:eye|Accuracy on digits that moved. Both networks saw only centred digits in training.}}

Nobody told the network what to look for. Here are the eight detectors that its first layer learned, and what each one sees in a 7:

<figure><img src="/img/writings/history/h2-filters.png" alt="A handwritten 7, eight small grey tables of learned weights, and below each the map that it makes from the 7" loading="lazy" /><figcaption>Our run. Top: the digit and the eight learned kernels. Bottom: the map that each kernel makes. Some answer mainly the flat stroke of the 7, others the sloping one.</figcaption></figure>

This test is kind to our CNN, because it takes the largest answer over the whole picture at the end. Real CNNs keep some sense of place, and they can lose accuracy when things move.

## 2012 to 2013: bigger, and then a look inside

For years, CNNs stayed with digits and small pictures. In 2012, **AlexNet** took the same plan to 1.2 million photos and two gaming cards, and won the ImageNet contest by a wide margin. [The page before this one](history-the-quiet-years-and-deep-learning.md#2012-a-computer-in-a-bedroom) tells that story in full.

The win raised a question: what had the network learned? In 2013, Matthew Zeiler and Rob Fergus of New York University found a way to project the activity of a deep layer back to pixels. Early layers answered corners, edges and colours. Later ones answered textures, then parts such as the faces of dogs, and at last whole objects.

They used the pictures as a doctor uses a scan. They saw gaps in AlexNet's first layer. So they made its kernels smaller, from 11 by 11 to 7 by 7, and moved them in steps of 2 pixels, not 4. The network got better.

## 2014: VGG and the small window

How deep should a network be? In Oxford, Karen Simonyan and Andrew Zisserman kept everything else plain. Their best networks used only 3 by 3 kernels, the smallest with a centre and a neighbour on every side. Then they stacked 16 to 19 layers with weights.

Why small ones? Three stacked 3 by 3 layers together look at a 7 by 7 area. Compare the weights, where $$C$$ is the number of maps that go in and come out:

$$
3 \times (3^2\,C^2) = 27\,C^2 \qquad \text{against} \qquad 7^2\,C^2 = 49\,C^2
$$

With $$C = 64$$, that is 110,592 against 200,704. The three small layers see the same area with 45% fewer weights. They also have three activations in place of one, so they can build more complex patterns.

Their network, **VGG**, came second in the 2014 contest with 7.3% errors. First was **GoogLeNet** with 6.7%. It was deeper, and used 12 times fewer weights than AlexNet.

## 2015: ResNet and the shortcut

Then depth hit a wall. Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun at Microsoft Research saw something odd. A plain network with 56 layers did worse than one with 20, even on its own training pictures.

That is strange. The deeper network could copy the 20 good layers and let the other 36 do nothing. So a good solution exists, and training does not find it. "Do nothing" turns out to be hard to learn for a stack of ordinary layers.

Their answer came from this puzzle: make "do nothing" the easy choice. Each block adds its input to its output.

$$
y = F(x) + x
$$

$$x$$ is the input of the block, $$F(x)$$ is what its layers compute, and $$y$$ is the output. The $$+\,x$$ is a **skip connection**, a shortcut around the layers. If the block has nothing to add, it only needs $$F(x) = 0$$.

Try it with numbers. Let $$x = 5$$ and let the best output be 5.2. A plain block receives 5 and must learn to make 5.2. In a residual block the shortcut carries the 5 forward, and the layers only add a small correction, $$F(x) = 0.2$$.

The way back is easier too. The slope of this sum is the slope of $$F$$ plus 1:

$$
\frac{dy}{dx} = F'(x) + 1
$$

$$F'(x)$$ is the slope of the block's own layers. If it is only 0.01, a plain block passes back 0.01 of the signal, and a residual block passes 1.01. So the signal has a way around the layers. (In the first ResNet, a ReLU follows the sum, so this holds where the sum is positive.)

> [!PAPER] He, Zhang, Ren and Sun (2015), Deep Residual Learning for Image Recognition · Figure 2 · page 2
> [![Figure 2 of the ResNet paper: two weight layers with a ReLU between them, and an identity shortcut from the input x that is added to their output to give F(x) plus x](/img/writings/history/h-resnet.png)](/img/writings/history/h-resnet.png)
>
> **What it says:** "Residual learning: a building block". Two weight layers compute $$\mathcal{F}(\mathbf{x})$$, and an "identity" path carries $$\mathbf{x}$$ around them.
>
> **What it means:**
>
> The curved arrow on the right is the whole idea, and it costs no weights. The authors say that fading gradients were not the main cause of their puzzle, because normal layers already kept the signal healthy. They call it a problem of optimisation: the deep plain network is hard to train well.

We repeated their puzzle in small, on 20,000 photos of the CIFAR-10 set:

[![Terminal: training error of plain and residual networks with 20 and 56 layers](/img/writings/history/h2_depth-run.png)](/img/writings/history/h2_depth-run.png)

The plain network with 56 layers still makes 54.6% errors on the photos it is trained on, and the one with 20 layers only 14.9%. So the problem is training, not too little data. Add the shortcuts, and the order turns round: 1.7% for 56 layers and 5.0% for 20. This is one run with ten passes, so the exact numbers would change in another one.

With shortcuts, the team trained a network of 152 layers. Six residual networks of different depths, voting together, won the 2015 contest with 3.57% errors. Others had tried related ideas earlier in 2015, such as the gated shortcuts of Highway Networks, by Rupesh Srivastava, Klaus Greff and Jürgen Schmidhuber. Those have gates, like an LSTM.

{{FIG:winners|Top-5 error of the winning team of each year. The dashed line is one trained person who tried the same test.}}

The dashed line needs care. It is a single trained person, who practised on 500 pictures and then made 5.1% errors on 1,500 others. A second person, with less practice, made 12%. Passing that line means "good at this test". It does not mean "sees like a person".

## 2020: the picture becomes a sentence

For eight years, seeing meant convolution. Then a team at Google asked what would happen without it. Alexey Dosovitskiy and colleagues cut a picture into squares of 16 by 16 pixels. They gave these squares, in order, to a [Transformer](history-the-transformer.md), a network made for words. This is the **Vision Transformer**, or ViT.

A CNN is built with two beliefs: that near pixels belong together, and that a pattern means the same everywhere. ViT has almost none of this. It must learn it.

- With about a million pictures, ViT did a little worse than a ResNet of similar size.
- With 14 to 300 million pictures, it did as well or better. Its best version, with even smaller squares, got 88.55% of the ImageNet pictures right with its first guess.

The authors put it in one short sentence: "large scale training trumps inductive bias". An inductive bias is a belief that is built in before any learning.

[Our series on the ViT paper](/papers/vit) goes through it step by step. [The series on SAM](/papers/sam) shows what such a network can do today: you click on an object, and it finds the outline.

{{SK:h2_line|In short: sixty years of seeing. Each step kept "find, then forgive", until the last one learned even that from data.}}

## What came of it, and what may come next

CNNs did not disappear. They can be small and fast, which suits phones and cameras, and many systems mix both kinds. The shortcut of ResNet lives in every Transformer, in the boxes named "Add & Norm".

The open questions are older than the networks:

- **How little data is enough?** A child does not need a million labelled photos.
- **What is understanding?** A network can name an object and still not know what will happen if it falls. Models that learn from video try to close this gap.
- **Does the brain do it this way?** The first layers look alike. Further up, as Hubel said, much is still unknown.

> [!NOTE] A thought
> Fukushima copied the brain, LeCun added a teacher, and ViT removed most of the copy. It is easy to read this as "biology did not matter". We read it another way. When data is scarce, a good built-in belief is worth a great deal, and nature had already found one.

> [!TAKEAWAYS]
> - Hubel and Wiesel found cells that answer lines (simple) and cells that forgive their place (complex).
> - Fukushima built that pair into a network in 1979. LeCun trained it with backpropagation in 1989.
> - Convolution slides one small detector everywhere, so it needs few weights and finds a pattern in any place.
> - ResNet's shortcut, y = F(x) + x, made very deep networks trainable.
> - The Vision Transformer showed that, with enough data, even convolution can be learned or replaced.

## Check yourself

<details><summary>The kernel has rows (−1, 0, 1). What does it give on a patch with rows (1, 0, 0)?</summary>

Each row gives 1 × (−1) + 0 + 0 = −1, so the output is −3. The edge has the opposite direction: bright on the left. After a ReLU this becomes 0.

</details>

<details><summary>Which part of a CNN plays the role of the complex cell?</summary>

Pooling. It keeps the strongest answer in a small area, so the exact place no longer matters.

</details>

<details><summary>Why can overfitting not explain the poor result of the 56-layer plain network?</summary>

It was worse than the 20-layer one on its own training pictures. Overfitting makes a network good on those and bad on new ones.

</details>

<details><summary>When would you choose a CNN over a Vision Transformer?</summary>

When you have few pictures or a small device. The built-in beliefs of the CNN replace data that you do not have.

</details>

**Next:** [Words as Numbers: Translation and the First Attention](history-words-and-attention.md). While some taught machines to see, others taught them to translate.

**References**

- [Hubel's Nobel lecture](https://www.nobelprize.org/uploads/2018/06/hubel-lecture.pdf)
- [Fukushima 1980](https://doi.org/10.1007/BF00344251)
- [Fukushima at the Franklin Institute](https://fi.edu/en/awards/laureates/kunihiko-fukushima)
- [LeCun et al. 1989](https://proceedings.neurips.cc/paper_files/paper/1989/hash/53c3bce66e43be4f209556518c2fcb54-Abstract.html)
- [LeCun et al. 1998](https://doi.org/10.1109/5.726791)
- [Zeiler and Fergus 2013](https://arxiv.org/abs/1311.2901)
- [VGG 2014](https://arxiv.org/abs/1409.1556)
- [GoogLeNet 2014](https://arxiv.org/abs/1409.4842)
- [ResNet 2015](https://arxiv.org/abs/1512.03385)
- [Highway Networks 2015](https://arxiv.org/abs/1505.00387)
- [the ImageNet challenge](https://arxiv.org/abs/1409.0575)
- [ViT 2020](https://arxiv.org/abs/2010.11929)

<!--PAGE
slug: history-words-and-attention
title: "Words as Numbers: Translation and the First Attention"
description: "2003 to 2016: how words became lists of numbers, how two networks played a game, and how a school exercise led to attention."
-->
You translate a text for a language class. Your eyes go to the foreign line, then to your own line, then back. You do not learn the whole sentence by heart first. You look back, each time at the word that you need now.

In 2014, Dzmitry Bahdanau, then an intern in Montreal, had a translation program that could not do this. It had to learn every sentence by heart. A memory of such exercises at school led to a new idea. Today, almost every large language model is built on it.

Two earlier steps had to come first: turning words into numbers, and turning a sentence into one vector.

{{SK:h2_road|In short: words became points, sentences became one point, and then attention removed the squeeze.}}

## 2003: the cat and the dog

A computer stores a word as a number in a list. "Cat" may be word 2,041 and "dog" word 977. Those numbers say nothing about meaning.

Yoshua Bengio's group in Montreal gave this example in 2003. A model reads "The cat is walking in the bedroom". It should then also expect "A dog was running in a room". But to a model that only counts word groups, the two sentences have almost nothing in common.

Their answer: give every word a list of numbers that the network can change while it learns. Words that are used alike will get lists that are alike. What the model learns about cats then helps with dogs.

> [!DEFINITION] Embedding
> A list of numbers (a vector) that stands for a word or another item. Items that are used in similar ways get vectors that point in similar directions.

<figure class="narrow"><img src="/img/writings/history/h2-bengio.jpg" alt="Yoshua Bengio in a portrait from 2019" loading="lazy" /><figcaption>Yoshua Bengio in 2019. Word vectors, GANs and attention all came out of his group in Montreal. Photo: Maryse Boyce, CC BY 4.0, via Wikimedia Commons.</figcaption></figure>

The model was 10 to 20% better than a strong counting method, by a measure called perplexity. Perplexity measures how surprised a model is by the next word, so lower is better. But the model was slow, mainly because it scored every word of the vocabulary at each step.

## 2013: word2vec

Tomas Mikolov and his colleagues at Google asked what could be left out.

Faster ways to score the vocabulary already existed. After that repair, the hidden layer cost the most time, so they removed it. They also made the task smaller. From one word, guess the words that stand near it. The result was **word2vec**. It could learn from 1.6 billion words in less than a day.

The version used most, skip-gram with negative sampling, works like a yes or no game. Take a real pair of neighbours, such as "strong" and "coffee". The model should say yes. Take a random pair, such as "strong" and "Tuesday". It should say no.

$$
P(\text{real pair}) = \sigma(\mathbf{x} \cdot \mathbf{y})
$$

The left side is the chance that the pair came from the text, and not from the random draw. $$\mathbf{x}$$ is the vector of the middle word. $$\mathbf{y}$$ is the vector of the other word, from a second table. The dot product $$\mathbf{x} \cdot \mathbf{y}$$ multiplies them number by number and adds the results, so it is large when they point the same way. The sigmoid $$\sigma$$ turns any number into a chance from 0 to 1: $$\sigma(z) = 1 / (1 + e^{-z})$$.

Take $$\mathbf{x} = (1, 2)$$ and $$\mathbf{y} = (2, 0)$$. The dot product is $$1 \times 2 + 2 \times 0 = 2$$, and $$\sigma(2) \approx 0.88$$. The model says "real pair" with 88%. If the pair is real, good. If it is random, training pushes the vectors apart.

Nobody tells the model what a word means. It learns only from the words around it, which is an old idea in linguistics.

### Test it: arithmetic with words

We trained a small word2vec on a laptop, on 16 million words of Wikipedia.

[![Terminal: the closest words to france, violin and bank, and the results of three sums with word vectors](/img/writings/history/h2_words-run.png)](/img/writings/history/h2_words-run.png)

The neighbours are good: France is next to Italy and Spain, and the violin next to the piano. Nobody told the model about countries or instruments.

The famous test is a sum: take "king", subtract "man", add "woman". In the work of Mikolov's group the nearest word was "queen". In our small model the first answer is "king" itself. Without the question words, "consort" wins and "queen" comes third. The next sum misses Rome. The third works: "walking" minus "walked" plus "played" gives "playing", once we remove the question words.

There is a catch in the famous version too. As Tal Linzen pointed out in 2016, most studies remove the question words from the answers. Without this rule, the winner is often just one of them.

### The limit: one word, one vector

Each word gets exactly one vector, whatever the sentence says. "Bank" in "river bank" and "bank" in "bank account" are the same point. In our model, all its neighbours are about money, and the river is lost. To fix this, the vector must depend on the sentence. People tried this early, for example with several vectors for each word. In 2018, models that read the whole sentence [became the standard](history-the-transformer.md).

## 2014: a sentence in one vector

Now to translation. At the time, translation programs cut a sentence into pieces, looked up each piece in large tables, and put the results together.

Could one network do it all? Nal Kalchbrenner and Phil Blunsom tried in 2013. In June 2014, Kyunghyun Cho and colleagues in Montreal described a pair of networks. In September, Ilya Sutskever, Oriol Vinyals and Quoc Le at Google built a large version, and called it **sequence to sequence** learning.

Both parts are recurrent networks, such as the [LSTM](history-teaching-a-network-to-remember.md). Such a network keeps a memory and updates it with every word. The numbers in this memory are its **state**.

One network, the **encoder**, reads the source sentence word by word. Its last state is a list of numbers that must hold the whole sentence. A second one, the **decoder**, writes the translation from that list, one word at a time.

> [!DEFINITION] BLEU
> A score for translations, from 0 to 100. It checks how many groups of one to four words also appear in a human translation. A text that is too short loses points.

A strong system of the old kind scored 33.3 on English to French. One of Google's networks scored 30.6, and five of them together scored 34.8.

One trick helped a great deal: they fed the source sentence in backwards. Then the first source word stands close to the first word of the translation. With this trick and a large network, Google's system stayed good on long sentences. The smaller networks in Montreal did not.

Would you translate a sentence of fifty words after one reading, with the page taken away?

## The idea from school

In Montreal, Bahdanau worked with Kyunghyun Cho and Yoshua Bengio on the same kind of network. On long sentences, its quality fell sharply. The first try was a fixed reading order, with a cursor that moves over the source text. Then:

> "So one day I had this thought that it would be nice to enable the decoder RNN to learn to search where to put the cursor in the source sequence. This was sort of inspired by translation exercises that learning English in my middle school involved."
>
> Dzmitry Bahdanau, in a message to Andrej Karpathy, [as printed by Turing Post](https://www.turingpost.com/p/attention)

The network was called RNNSearch. The word **attention** came from Bengio, in one of the last passes over the paper.

### How it works

Keep the encoder's state for every source word, not only the last one. Bahdanau's encoder also read the sentence in both directions, so each state knew the words on both sides. Before the decoder writes a word, it scores each state: how useful are you now? The scores become shares that add up to 1. Then it takes the weighted mix.

$$
s_j = v^\top \tanh(W q + U h_j), \qquad \alpha_j = \frac{e^{s_j}}{\sum_k e^{s_k}}, \qquad c = \sum_j \alpha_j\, h_j
$$

$$h_j$$ is the encoder's state for source word $$j$$, and $$q$$ is the decoder's state just before it writes. $$s_j$$ is the score of word $$j$$. The tables $$W$$ and $$U$$ and the vector $$v$$ are learned weights, and tanh squeezes numbers to between −1 and 1. So the scores change with every word that is written.

The middle formula, called **softmax**, turns the scores into shares $$\alpha_j$$, where $$k$$ runs over all source words. The result $$c$$ is the **context**, the mix that the decoder reads.

First a score by hand: if all weights are 1, $$q = 0$$ and $$h_j = 1$$, it is $$\tanh(1) \approx 0.76$$.

Now a separate example for the shares, with three source words and the scores 2, 1 and 0. Then $$e^2 \approx 7.39$$, $$e^1 \approx 2.72$$ and $$e^0 = 1$$, with the sum 11.11. The shares are 0.67, 0.24 and 0.09.

| Source word | Score | Share | State | Share × state |
|---|---|---|---|---|
| first | 2 | 0.67 | 10 | 6.65 |
| second | 1 | 0.24 | 20 | 4.89 |
| third | 0 | 0.09 | 30 | 2.70 |
| **sum** | | 1.00 | | **14.2** |

(The last column uses the shares before rounding.) The context, about 14.2, is closest to the first word's state, but every word adds something. In a real network each state is a list of numbers, not one.

> [!PAPER] Bahdanau, Cho and Bengio (2014), Neural Machine Translation by Jointly Learning to Align and Translate · Abstract · page 1
> [![The Bahdanau abstract, with fixed-length vector is a bottleneck, (soft-)search and relevant to predicting a target word highlighted](/img/writings/history/h-bahdanau.png)](/img/writings/history/h-bahdanau.png)
>
> **What it says:** the authors "conjecture that the use of a fixed-length vector is a bottleneck". They let the model "(soft-)search" for the parts of the source sentence that are "relevant to predicting a target word".
>
> **What it means:**
>
> "Soft" is the important word. The model does not pick one source word. It gives every word a share, and shares can be changed a little at a time. So backpropagation can train them, with nobody marking which word belongs to which.

Others had been close. In 2013, Alex Graves used a soft window that slides over a text while a network writes it by hand. Bengio also names earlier work on networks that look at parts of a picture.

### Did it help?

{{FIG:bleu|BLEU scores from Table 1 of the 2014 paper, on all test sentences. The number in each name is the longest sentence used in training.}}

This is the same test set as Google's, but the networks and the training differ. So compare the bars in this chart with each other. With sentences of up to 50 words in training, the score rose from 17.8 to 26.8. The network with attention that saw only short sentences, of up to 30 words, even beat the plain network that saw long ones. The old phrase tables still scored higher on this test, 33.3. On sentences where the network knew every word, the two were close.

### Test it: one vector against a soft search

We gave two small networks a task that is pure memory: read a row of digits and write it backwards. One passes on a single vector. The other may look back.

[![Terminal: share of rows written backwards with no mistake, by length, with one vector and with attention](/img/writings/history/h2_attention-run.png)](/img/writings/history/h2_attention-run.png)

Rows of 4 digits are easy for both. At 12 digits, the network with one vector gets 81% of the rows right. At 20 digits, it gets almost none, 0.4%. The network that may look back still gets 97%. Its state has the same size, 64 numbers, but it has more weights in total, because the scoring needs some.

{{FIG:align|Each row is one written digit, and the blue cell shows where the network looked. The path runs from the right end of the input to the left. Nobody told it to.}}

Look closely: after the first row, the network looks one place to the right of the digit that it writes. That works, because the state after "2, 6" still remembers the 2. So a share tells us which state was read, not exactly which word mattered.

Compare the two networks side by side.

{{SCENE:ds_h2_look|Two ways to write a row of digits backwards. On the first, all digits must pass through one vector. Press "Look back": each written digit gets its own link to the state that the network read, and the links cross in a clear pattern.}}

Our task has one right place to look for every output. Real translation is messier, because words change order and one word can become three.

## The same year, the same city: two networks play a game

One more story from Montreal belongs here, because it also joins two networks. It was an evening in 2014. Ian Goodfellow was out with friends to celebrate a finished doctorate. They asked him about a hard problem: a computer that makes its own photos. At the time, such pictures were blurry, and faces could miss an ear.

As he later told a journalist, the idea came in the pub. Let two networks play against each other. He went home, wrote the code that night, and it worked the first time.

The **generator** makes pictures from random noise. The **discriminator** sees real and made pictures, and says how likely each one is real. Each learns from the other. The paper compares them with forgers of money and the police.

> [!DEFINITION] Generative model
> A model that makes new examples that look like its training data: faces, sentences, music. A **discriminative** model only puts labels on data that it is given.

$$
V = \log D(x) + \log\bigl(1 - D(G(z))\bigr)
$$

$$x$$ is a real picture, $$z$$ is random noise, and $$G(z)$$ is the picture that the generator makes from it. $$D$$ gives the chance, from 0 to 1, that a picture is real. The discriminator wants $$V$$ high, and the generator wants it low. The real game takes the average over many pictures.

Say the discriminator gives the real picture 0.9 and the fake 0.2. Then $$V = \ln 0.9 + \ln 0.8 \approx -0.11 - 0.22 = -0.33$$. If the forger becomes perfect, the police can only guess, 0.5 for both. Then $$V = 2 \ln 0.5 \approx -1.386$$. The generator has pushed $$V$$ down.

{{SK:h2_gan|In short: a forger and a detective. Each mistake of one is a lesson for the other.}}

These **generative adversarial networks**, or GANs, made sharp pictures. By the end of 2018, NVIDIA's StyleGAN drew faces of people who do not exist. But the game is hard to keep in balance, and diffusion models later replaced GANs for most picture making.

## Two tools that stayed

Two papers from the same months are in almost every network since.

**Adam** (Diederik Kingma and Jimmy Ba, December 2014) gives every weight its own step size. It divides the average slope by the usual size of the slope. If the slope stays about the same, the weight takes full steps, however small the slope is. If it jumps back and forth, the steps become small.

<details><summary>The first step of Adam, by hand</summary>

Adam keeps two running averages for each weight: $$m$$ of the slope $$g$$, and $$v$$ of the squared slope. At each step, $$m$$ keeps 90% of its old value and adds 10% of $$g$$. And $$v$$ keeps 99.9% and adds 0.1% of $$g^2$$. The step is:

$$
\Delta w = -\alpha\, \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
$$

$$\alpha$$ is the chosen step size, and $$\epsilon$$ is a tiny number that prevents a division by zero. The hats mean a correction, because the averages start from zero: at step $$t$$, divide $$m$$ by $$1 - 0.9^t$$ and $$v$$ by $$1 - 0.999^t$$. At the first step, $$\hat{m} = g$$ and $$\hat{v} = g^2$$.

With $$\alpha = 0.001$$ and $$g = 100$$, the step is $$-0.001 \times 100 / 100 = -0.001$$. With $$g = 0.01$$, it is $$-0.001 \times 0.01 / 0.01 = -0.001$$, almost exactly the same. Plain gradient descent would make the two steps 10,000 times different.

</details>

**Batch normalisation** (Sergey Ioffe and Christian Szegedy, February 2015) rescales the values inside a network to a steady size during training. In one test, a network with it, larger steps and a few other changes reached the same accuracy in 14 times fewer steps. Why does it work? The authors believed that it keeps the inputs of each layer stable. In 2018, a group at MIT showed that this has little to do with it: the method makes the error surface smoother.

## 2016: out of the lab

In September 2016, Google described a translation system with deep LSTMs and attention. People scored translations of simple sentences from 0 to 6. The new system closed about 60% of the gap between the old system and human translators. Google reported this as 60% fewer errors. One basic model for English to French trained for about 6 days on 96 GPUs.

That last number shows the next problem. An LSTM reads one word after the other. Word 50 must wait for word 49, and hundreds of cores wait with it. Attention had made the long memory of the LSTM less important. A few people began to ask whether the LSTM was needed at all.

## What came of it, and what may come next

The weighted look back is now the heart of almost every large language model. The model now looks back at its own text, not at a second one. It computes the scores in another way, with [a query, a key and a value](history-the-transformer.md) for each word. The sum with shares is the one on this page.

Some questions from 2014 are still open:

- **How far back can a model look?** Every look back costs work, and long texts make it expensive. [Newer designs](/attention) read only some of the earlier words.
- **Do the shares explain the answer?** They show where a network looked. They do not prove why it decided.
- **Is a vector a meaning?** Word vectors also [learned the prejudices](https://arxiv.org/abs/1607.06520) in their texts. What a model learns from us includes our faults.

> [!NOTE] A thought
> Bahdanau did not find attention in a theory. The idea came from a memory of doing the task by hand. Many good ideas on these pages began with that simple question: what do I do when I do this? Anyone can ask it, without a single GPU.

> [!TAKEAWAYS]
> - Embeddings give words that are used alike similar lists of numbers.
> - A GAN trains two networks against each other: one makes, one judges.
> - Sequence to sequence learning squeezed a sentence into one vector. In the smaller networks, long sentences suffered.
> - Attention keeps all the states and takes a weighted mix of them for each word that it writes.
> - It was trained with no labels that say which word belongs to which.

## Check yourself

<details><summary>Two scores are equal. What shares does softmax give them, if there are only these two?</summary>

One half each. Equal scores always get equal shares, and the shares add up to 1.

</details>

<details><summary>Why did it help to feed the source sentence in backwards?</summary>

The first source words then stand right before the first words of the translation. The network has to carry them over fewer steps.

</details>

<details><summary>Why can word2vec not tell a river bank from a bank account?</summary>

It stores one vector for each word, not for each use. The vector is a mix of all the uses in the training text.

</details>

<details><summary>In a GAN, the discriminator says 0.5 for every picture. Is that good news?</summary>

It can be: the fakes may be so good that it can only guess. It can also mean that the discriminator is weak. You must look at the pictures to know.

</details>

**Next:** [From Go to Proteins: AlphaGo and AlphaFold](history-alphago-and-alphafold.md). The same years, in London: a game that computers could not play.

**References**

- [Cho et al. 2014](https://arxiv.org/abs/1406.1078)
- [Bengio et al. 2003](https://www.jmlr.org/papers/v3/bengio03a.html)
- [word2vec 2013](https://arxiv.org/abs/1301.3781)
- [negative sampling 2013](https://arxiv.org/abs/1310.4546)
- [Linzen 2016](https://arxiv.org/abs/1606.07736)
- [GAN 2014](https://arxiv.org/abs/1406.2661)
- [MIT Technology Review on Goodfellow](https://www.technologyreview.com/2018/02/21/145289/the-ganfather-the-man-whos-given-machines-the-gift-of-imagination/)
- [StyleGAN 2018](https://arxiv.org/abs/1812.04948)
- [Sutskever et al. 2014](https://arxiv.org/abs/1409.3215)
- [Bahdanau et al. 2014](https://arxiv.org/abs/1409.0473)
- [Graves 2013](https://arxiv.org/abs/1308.0850)
- [Adam 2014](https://arxiv.org/abs/1412.6980)
- [batch normalisation 2015](https://arxiv.org/abs/1502.03167)
- [Santurkar et al. 2018](https://arxiv.org/abs/1805.11604)
- [Google's translation system 2016](https://arxiv.org/abs/1609.08144)

<!--PAGE
slug: history-alphago-and-alphafold
title: "From Go to Proteins: AlphaGo and AlphaFold"
description: "2016 to 2024: how learned judgement and search beat a Go champion, and how the same people predicted the shapes of proteins and won a Nobel Prize."
-->
Seoul, March 2016, the second game. On one side of the board sits Lee Sedol, who has won 18 world titles. On the other side sits a person who places stones for a computer program. At move 37, the program asks for a stone in a place where no expert would put it. The commentators think that it is a mistake.

About a hundred moves later, that stone stands exactly where it is needed. The program, **AlphaGo**, wins the game.

<figure class="narrow"><img src="/img/writings/history/img-alphago.png" alt="A Go board showing the full record of game 2 between Lee Sedol, playing white, and AlphaGo, playing black, with every move numbered" loading="lazy" /><figcaption>The full record of game 2, which AlphaGo (black) won. Move 37 is the black stone at P10, on the right side. Diagram by Wesalius, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

Four years later, people from the same company solved a problem that biologists had worked on for fifty years. This page follows the line from one to the other. It is shorter than you might think.

## Why Go was so hard

Go is played with black and white stones on a board of 19 by 19 lines. You win by surrounding more space than your opponent. A child can learn the rules in ten minutes.

There are about $$10^{170}$$ possible positions, more than the atoms in the universe. [Deep Blue](history-the-quiet-years-and-deep-learning.md) had won at chess by checking 200 million positions a second. In Go, that does not help. There are too many moves, and no simple rule says who is ahead. Strong players often say that a move "feels" right.

Demis Hassabis knew games from the inside. He played chess at four, was a master at 13, and made computer games as a teenager. Later he studied the brain. In 2010, he co-founded DeepMind in London. Games were its first test ground, because a game has clear rules, a clear score, and as many practice matches as you want.

## Two kinds of judgement, and a search

The team, led by David Silver and Aja Huang, gave the program two things that a strong player has.

- **Which moves are worth a look?** The **policy network** sees the board and gives every move a chance. It learned from 30 million positions of games between strong human players. It named the human's move 57% of the time.
- **Who is winning?** The **value network** sees a board and predicts the result, from −1 (a sure loss) to +1 (a sure win). It learned from games that the program played against itself.

Both are [convolutional networks](history-the-story-of-the-cnn.md) that look at the board like a picture. A second copy of the policy improved by **reinforcement learning**: it played against older versions of itself and strengthened the moves that won. Its games taught the value network. The search used the first copy, which had learned from people. [That method has its own pages](reinforcement-learning-history.md).

A small tree shows what each of the two saves.

{{SCENE:ds_h2_tree|A toy game with 5 moves at every turn, 4 turns deep. Without help the search meets 780 positions. Press "Policy" to keep only the two best moves each time, and "Policy, value" to stop after two turns and judge the board there.}}

Then comes the search. It looks ahead along the most promising lines, a little deeper each time. But which line comes next: the move that has done best so far, or the one that has hardly been tried? At every step the search picks the move with the highest sum:

$$
Q(a) + c\, P(a)\, \frac{\sqrt{N}}{1 + n(a)}
$$

A "look" is one trip down the tree of possible moves. $$a$$ is a move. $$Q(a)$$ is the average result of the looks that took it, seen by the player who moves. A win for one side is a loss for the other, so the sign changes at every level.

$$P(a)$$ is the chance that the policy network gave it. $$N$$ is the number of looks so far, and $$n(a)$$ is how many of them took this move. The constant $$c$$ sets how curious the search is.

The first part says "do what has worked". The second says "try what looks good and has had little attention". It shrinks as $$n(a)$$ grows.

Take $$N = 100$$ and $$c = 1$$, and say that two moves lead. Move A has $$Q = 0.5$$, $$P = 0.6$$ and 59 looks: $$0.5 + 0.6 \times 10 / 60 = 0.6$$. Move B has $$Q = 0.4$$, $$P = 0.3$$ and 9 looks: $$0.4 + 0.3 \times 10 / 10 = 0.7$$. B wins, so the next look goes to B, although A has the better average. When the time is up, the program plays the move that got the most looks.

{{SK:h2_search|In short: the policy network cuts the width of the tree, and the value network cuts its depth.}}

In October 2015, AlphaGo beat the European champion Fan Hui by 5 games to 0. In those games it looked at thousands of times fewer positions than Deep Blue had. The authors call this "an approach that is perhaps closer to how humans play".

### Test it: AlphaGo's recipe on a small board

Go needs large machines. Connect Four, where you drop discs and must get four in a row, fits on a laptop. We used the same recipe. A slow teacher program plays games. A small network learns the teacher's moves and who won. Then three players meet.

[![Terminal: results of 200 games each between the network alone, the search alone, and the two together](/img/writings/history/h2_four-run.png)](/img/writings/history/h2_four-run.png)

The network is not strong by itself. It names the teacher's move only 40% of the time. A search with 50 looks, which judges a position by one game of random moves, is about as good: it scores 44% against the network.

Put the two together, and the result is a different player. It scores 93% against the network alone and 84% against the search alone. The network tells the search where to look, and the search corrects the network's mistakes.

Our version is simpler than AlphaGo. It has no practice against itself, and its search asks only the value network. The first AlphaGo also played quick random-like games to the end, and mixed the two answers.

## Move 37, and move 78

In March 2016, more than 200 million people watched the match in Seoul. AlphaGo won by 4 games to 1. DeepMind puts the chance of a move like 37 at 1 in 10,000.

> "I thought AlphaGo was based on probability calculation and that it was merely a machine. But when I saw this move, I changed my mind. Surely, AlphaGo is creative."
>
> Lee Sedol, as quoted by [Google DeepMind](https://deepmind.google/research/alphago/)

In game 4, Lee answered. His move 78 was just as unlikely, also 1 in 10,000, and it led to the only win for the human side. It is worth remembering: a person found the hole in the program.

In 2017, **AlphaGo Zero** dropped the human games and learned only by playing against itself. After three days it beat the version from Seoul by 100 games to 0. [The story of reinforcement learning](reinforcement-learning-history.md) explains how.

## The other puzzle: how does a protein fold?

Your body runs on **proteins**. Each one is a chain of small parts, the amino acids, like beads on a string. There are 20 kinds of beads. The string folds itself into a shape, some within milliseconds, and the shape largely decides what the protein can do. It may carry oxygen, cut food, or hold a virus.

In 1972, Christian Anfinsen won a Nobel Prize for work on one such chain. He had unfolded it, and it folded back by itself. So, in its normal surroundings, the order of the beads is enough to fix the shape. In his lecture, he looked ahead:

> "It is certain that major advances in the understanding of cellular organization, and of the causes and control of abnormalities in such organization, will occur when we can predict, in advance, the three dimensional, phenotypic consequences of a genetic message."
>
> Christian Anfinsen (Nobel Prize in Chemistry 1972), [Nobel lecture](https://www.nobelprize.org/uploads/2018/06/anfinsen-lecture.pdf), 1972

<figure class="narrow"><img src="/img/writings/history/h2-anfinsen.jpg" alt="Christian Anfinsen in a portrait from 1969" loading="lazy" /><figcaption>Christian Anfinsen in 1969. Photo: Edward A. Hubbard, National Institutes of Health, public domain, via Wikimedia Commons.</figcaption></figure>

The order of the beads is easy to read from DNA. The shape is not. Measuring one can take years and costly machines. And trying all shapes on a computer is hopeless. Cyrus Levinthal pointed this out in 1969. A typical chain has so many possible shapes that a search would take longer than the age of the universe.

Does that remind you of something? Too many possibilities to search, but perhaps patterns to learn. It is the problem of Go again.

### A contest with closed envelopes

In 1994, John Moult and Krzysztof Fidelis started **CASP**, a contest every two years. Laboratories that have just measured a new shape keep it secret. Teams get only the order of the beads and send in their prediction. Then the envelopes are opened.

The score is called **GDT**. Lay the predicted chain over the measured one, as well as you can. Count the beads that are close to their true place, at four distances:

$$
\text{GDT} = \frac{P_1 + P_2 + P_4 + P_8}{4}
$$

$$P_1$$ is the percentage of beads within 1 **angstrom** of the right place, $$P_2$$ within 2, and so on. An angstrom is a tenth of a billionth of a metre. A carbon atom is about 1.4 angstroms wide.

The real score looks for the best placement again at each of the four distances. Here we keep one placement, to see the sum.

Take four beads that are 0.5, 1.5, 3 and 9 angstroms away. Within 1 there is one of four, 25%. Within 2 it is 50%. Within 4 and 8 it is 75%. So GDT is $$(25 + 50 + 75 + 75) / 4 = 56.25$$.

As a rule of thumb, a score of about 90 is close to what a laboratory measurement gives.

## AlphaFold

How did a Go team come to proteins? As a student in Cambridge in the 1990s, Hassabis had a friend, Tim Stevens, who kept talking about this problem. Hassabis did not forget it. In 2016, within months of the match in Seoul, DeepMind set up a small protein team.

Its first system won at CASP in 2018. It predicted distances between beads and then bent the chain to fit them. That was better than the rest, but not yet good enough to replace a measurement. And then, says the Nobel committee's own account, the team reached a dead end.

A fairly new member had ideas. John Jumper had studied physics, and he had written simulations of proteins on small computers because large ones were not available. He and Hassabis led a complete rebuild. The new **AlphaFold 2** had two sources of information.

- **Relatives.** The same protein exists in many animals, plants and bacteria, with small changes. If two beads often change together, they may touch in the folded shape. It is a clue, not a proof. This idea is older than AlphaFold.
- **Pairs.** The network keeps a table with one entry for each pair of beads, and updates it again and again. It uses [attention](history-words-and-attention.md), the look back from translation. If A is near B, and B is near C, then A cannot be far from C.

It learned from about 170,000 measured shapes that laboratories had shared for fifty years in the public Protein Data Bank. Without that patient work, there would have been nothing to learn from.

{{SK:h2_fold|In short: read the chain, compare it with its relatives, work out who sits near whom, and place the beads.}}

In 2020, at CASP14, the middle score of AlphaFold 2 was 92.4. In the hardest group it was 87.0. The typical error of the main chain was 0.96 angstroms, less than the width of an atom. The next best method was at 2.8. (This is a median over the parts of proteins in the contest. The error is the root of the mean squared distance, without the worst 5% of each chain.)

### Test it: score a prediction yourself

The predictions are free, and so are the measured shapes. We downloaded both for two human proteins, and wrote the GDT score ourselves.

[![Terminal: GDT scores of AlphaFold predictions for carbonic anhydrase and calmodulin](/img/writings/history/h2_fold-run.png)](/img/writings/history/h2_fold-run.png)

Carbonic anhydrase 2 helps your blood carry carbon dioxide. Its prediction is almost perfect: 99.7. All but one of the 258 compared beads are within 1 angstrom.

{{FIG:fold|Left: predicted and measured chains of carbonic anhydrase 2 lie on top of each other. Right: calmodulin while it holds another molecule, against the one predicted shape.}}

Calmodulin is different. Against its open shape the prediction scores 58.3, and against the shape that holds another molecule, 50.7. This is not simply an error. Calmodulin has two ends on a flexible link. It opens, closes, and wraps around other molecules. The database gives **one** picture of a thing that moves.

Two warnings. This is not a blind test, because these shapes were public long before AlphaFold learned. It is easy on the system. And our search for the best placement is simple, so it can miss a slightly better fit.

## The prize, and the other half

In July 2022, DeepMind and the European Bioinformatics Institute had put over 200 million predicted shapes online, free for everyone. In October 2024, Hassabis and Jumper shared one half of the Nobel Prize in Chemistry "for protein structure prediction".

<figure><img src="/img/writings/history/h2-hassabis-jumper.jpg" alt="Demis Hassabis and John Jumper side by side at a table with microphones" loading="lazy" /><figcaption>Demis Hassabis and John Jumper at the Nobel Prize press conference in Stockholm, December 2024. Photo: Jennifer 8. Lee, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

The other half went to David Baker of the University of Washington "for computational protein design". He asked the reverse question: if I want this shape, which chain makes it? In 2003 his group had built Top7, a protein with a shape that nobody had seen in nature.

> "These systems, they're tools. They're very good for analyzing data and finding patterns and structure in data. But, you know, they can't, figure out what the right question is to ask, or the right hypothesis, or the right conjecture."
>
> Demis Hassabis (Nobel Prize in Chemistry 2024), [telephone interview](https://www.nobelprize.org/prizes/chemistry/2024/hassabis/interview/) on the day of the prize, 2024

## What came of it, and what may come next

Hassabis's Nobel lecture lists three signs of a problem that fits this approach. The number of possibilities is huge. There is a clear score. And there is a lot of data, or a good simulator.

The line goes on. In 2024, **AlphaFold 3** added DNA, RNA and small molecules such as drugs. **AlphaProof** learned to search for mathematical proofs, with a method from AlphaGo's family. Together with AlphaGeometry 2 it scored 28 of 42 points on the problems of the Mathematical Olympiad, the level of a silver medal. People first had to translate the problems into a formal language, and some answers took days.

**AlphaEvolve** searches for better computer code. In language, models that [think before they answer](history-the-transformer.md) also add a kind of search to learned judgement.

What is still open:

- **Movement.** Proteins bend and change partners. The authors of AlphaFold 3 name this among its limits.
- **From shape to medicine.** A shape can save years in the search for a drug. Trials in people still take years, and many candidates fail.
- **Problems with no score.** What is the GDT of a good question, or of a fair law?

> [!NOTE] A thought
> AlphaFold is sometimes told as a victory of machines over biologists. We see it the other way round. Thousands of people measured shapes by hand for fifty years, shared them, and built an honest contest. A field that wants its own AlphaFold could start there: share the data, and agree on a fair test.

> [!TAKEAWAYS]
> - AlphaGo joined a policy network (what to look at), a value network (who is winning) and a search.
> - It beat Lee Sedol 4 to 1 in March 2016. Lee's move 78 won the fourth game.
> - AlphaFold 2 predicts a protein's shape from its chain, with a middle score of 92.4 at CASP14.
> - It rests on about 170,000 shapes that laboratories measured and shared.
> - It gives one shape for each chain, and some proteins have many.

## Check yourself

<details><summary>What would happen to the search if the policy network gave a brilliant move almost no chance?</summary>

The second part of the sum would be tiny, so the search would hardly ever try the move. It could miss it. That is why a surprising move, like Lee's 78, can hurt such a program.

</details>

<details><summary>Three beads are 0.8, 0.9 and 5 angstroms away, and we keep that placement. What is the GDT?</summary>

Within 1, 2 and 4: two of three, 66.7% each. Within 8: 100%. The mean is (66.7 + 66.7 + 66.7 + 100) / 4 = 75.

</details>

<details><summary>Why is a blind contest better than a test on known proteins?</summary>

A program may have seen the known shapes in training. In a blind contest nobody, and no program, can know the answer.

</details>

<details><summary>Two beads far apart on the chain often change together across many animals. What does that suggest?</summary>

They may touch in the folded shape: when one changes, a matching change in the other can save the fit. It is only a clue, because both could also depend on a third bead.

</details>

**Next:** [the Transformer](history-the-transformer.md). In 2017, eight people took attention and threw the rest away.

**References**

- [AlphaProof 2024](https://deepmind.google/blog/ai-solves-imo-problems-at-silver-medal-level/)
- [AlphaGo 2016](https://doi.org/10.1038/nature16961)
- [DeepMind on AlphaGo](https://deepmind.google/research/alphago/)
- [ten years of AlphaGo](https://deepmind.google/blog/10-years-of-alphago/)
- [AlphaGo Zero 2017](https://doi.org/10.1038/nature24270)
- [AlphaFold 1](https://doi.org/10.1038/s41586-019-1923-7)
- [AlphaFold 2](https://doi.org/10.1038/s41586-021-03819-2)
- [DeepMind on CASP14](https://deepmind.google/blog/alphafold-a-solution-to-a-50-year-old-grand-challenge-in-biology/)
- [AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w)
- [the AlphaFold database](https://alphafold.ebi.ac.uk/)
- [the 2024 prize](https://www.nobelprize.org/prizes/chemistry/2024/press-release/)
- [its background for the public](https://www.nobelprize.org/prizes/chemistry/2024/popular-information/)
- [for scientists](https://www.nobelprize.org/uploads/2024/10/advanced-chemistryprize2024.pdf)
- [MIT Technology Review on AlphaFold](https://www.technologyreview.com/2022/02/23/1045016/ai-deepmind-demis-hassabis-alphafold/)
- [Hassabis's lecture slides](https://www.nobelprize.org/uploads/2024/12/hassabis-lecture.pdf)
