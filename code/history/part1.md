---
title: "How AI Got Here: a Brain Cell Drawn as a Switch"
description: "The start of the whole story, 1943 to 1958: a doctor and a teenager turn a brain cell into logic, Turing asks his question, and a machine learns from its own mistakes."
date: 2026-10-21
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 1
motif: timeline
accent: "#e0a96d"
---

In the winter of 1917 a teacher at Haverford College asked a new student what he wanted to do with his life. He did not know. But he had one question: "What is a number, that a man may know it, and a man, that he may know a number?" The teacher smiled. "Friend, thee will be busy as long as thee lives."

The student was Warren McCulloch, and he told this story [in a lecture in 1960](https://vordenker.de/ggphilosophy/mcculloch_what-is-a-number.pdf). His question led him to describe a brain cell as a switch. That is where our story begins.

> [!TIP] Welcome: what this series is
> You ask a computer a question, and it answers in full sentences. This series tells how we got here, from 1943 to 2026, in the order in which it happened. It follows neural networks up to today's assistants, then goes back for classical machine learning and for learning from reward. It ends inside a modern language model. Each page takes about 15 minutes. You meet the people, try their ideas with small numbers, and see old machines rebuilt and running.

{{FIG:old1_1|The eras overlap, and they get shorter. This page covers the first one, up to 1958.}}

> [!NOTE] One thread for the whole story
> A machine that learns needs three things. It needs a **model** with knobs to turn, **data** or experience that shows what is good, and **compute** to turn the knobs many times. In each era, look for the one that is missing.

## Before the machines: the brain is made of cells

At the end of the 1800s, people could look at brain tissue, but they saw a tangle. The Italian doctor Camillo Golgi found a stain that colours only a few cells, and colours them completely. The Spanish scientist Santiago Ramón y Cajal used that stain, and drew what he saw by hand.

<figure class="narrow"><img src="/img/writings/history/img-cajal.png" alt="Three hand-drawn columns of human cortex by Ramón y Cajal, showing many neurons with branching fibres in layers" loading="lazy" /><figcaption>Neurons in three areas of the human cortex, drawn by Santiago Ramón y Cajal and published in 1899. Public domain, via Wikimedia Commons.</figcaption></figure>

The two men read the same kind of picture in opposite ways. Golgi believed in one connected web. Cajal saw separate cells that touch. They shared the Nobel Prize in Physiology or Medicine in 1906. Cajal used his lecture to defend the cells, and still left a door open:

> "We cannot reject, a priori, the possibility that the inextricable forest of the brain [...] does not still possess some enigmatic system of filaments binding the neuronal whole."
>
> Santiago Ramón y Cajal, Nobel Prize in Physiology or Medicine 1906, [Nobel lecture](https://www.nobelprize.org/uploads/2018/06/cajal-lecture.pdf), 1906

The brain cell got a name: the **neuron**. It has many thin branches that collect signals from other cells. It has one long fibre that sends a signal on.

## 1943: McCulloch and Pitts

### How the idea came

McCulloch studied philosophy and psychology, and then became a doctor to learn how the nervous system works. In the 1920s he looked for the smallest possible event of the mind. He called it a "psychon". It should either happen or not happen, and nothing in between.

Then came the link. "In 1929 it dawned on me that these events might be regarded as the all-or-none impulses of neurons," he said in the same lecture. A neuron fires or it does not. A statement in logic is true or it is false. Perhaps a net of neurons is a net of statements.

For more than ten years he could not make the mathematics work. Signals that run in a circle defeated him. In Chicago he met Walter Pitts, "then in his teens, who promptly set me right in matters of theory". Their joint paper came out in 1943.

<figure class="narrow"><img src="/img/writings/history/h1-pitts.jpg" alt="Two men with glasses lean over a frog that one of them holds on his open hand" loading="lazy" /><figcaption>Walter Pitts and Jerome Lettvin with a frog from their later experiments on vision. Photo uploaded by Iapx86, CC BY-SA 3.0, via Wikimedia Commons.</figcaption></figure>

> [!PAPER] McCulloch and Pitts (1943), A Logical Calculus of the Ideas Immanent in Nervous Activity · page 1 of the 1990 reprint
> [![The title and abstract of the 1943 paper, with the words all-or-none and can be treated by means of propositional logic marked](/img/writings/history/h1-mcculloch.png)](/img/writings/history/h1-mcculloch.png)
>
> **What it says:** because nerve activity is "all-or-none", neural events "can be treated by means of propositional logic".
>
> **What it means:**
>
> Propositional logic is the logic of AND, OR and NOT. The authors say that you can write down what a net of neurons does as a formula. They also go the other way. Give them a formula of the right kind, and they can build a net that computes it.

### The switch

Think of a light that turns on only when enough of its switches are pressed. That is the whole model.

> [!DEFINITION] Artificial neuron
> A small unit of computation. It takes several numbers, combines them into one, and gives an output. In the 1943 version, inputs and output are only 0 or 1. The output is 1 when enough inputs are 1. "Enough" is a fixed number, the **threshold**.

{{SK:h1_switch|With a threshold of 2, the cell fires only when both inputs are on. With a threshold of 1, either input is enough. There were also inputs that could forbid the cell to fire. Add one input that is always on, and a forbidding input gives NOT.}}

AND, OR and NOT are the parts from which every logic circuit is made. So nets of these cells can do what logic circuits do. The last lines of the theory go further. With a tape to write on, a net can compute what a Turing machine can, and nothing more. John von Neumann used the paper when he taught the theory of computing machines, McCulloch recalled.

### What was missing

Who sets the threshold, and who decides which cell connects to which? In 1943 the answer was: a person. The authors knew that real brains change with experience. They showed that learning could be imitated by a fixed net with circles in it. They gave no method by which a net could find its own connections.

In 1949 the psychologist Donald Hebb offered a guess about living brains in his book [*The Organization of Behavior*](https://pure.mpg.de/rest/items/item_2346268_3/component/file_2346267/content). If cell A often helps to fire cell B, some change makes A better at firing B. Practice strengthens the link. It was an idea about biology, in words, and not yet a recipe for a machine.

## 1950: Turing asks the question

In 1950 the British mathematician Alan Turing published ["Computing Machinery and Intelligence"](https://courses.cs.umbc.edu/471/papers/turing.pdf). He found the question "Can machines think?" "too meaningless to deserve discussion". So he replaced it with a game.

A judge exchanges typed messages with a person and a machine, and must say which is which. He called it the **imitation game**. We call it the Turing test.

<figure class="narrow"><img src="/img/writings/history/img-turing.jpg" alt="A black-and-white school portrait of Alan Turing as a teenager in a suit and tie" loading="lazy" /><figcaption>A passport photo of Alan Turing at about 16, taken around 1928. Photographer possibly Arthur Reginald Chaffin. Public domain, via Wikimedia Commons.</figcaption></figure>

He also made a forecast with numbers, which is rare and brave. Here it is next to what he needed:

| Turing's forecast of 1950 | His number |
|---|---|
| When | in about 50 years, so around 2000 |
| Memory of the computer | about 10⁹, which he counted in binary digits (bits) |
| Length of the talk | 5 minutes |
| Result | the average judge is right no more than 70% of the time |

10⁹ bits is 125 million bytes, or 125 MB. A phone of today has dozens of times more working memory. Memory was not the missing part.

The boldest part of the paper comes near the end. Why write a program for an adult mind at all?

> "Instead of trying to produce a programme to simulate the adult mind, why not rather try to produce one which simulates the child's?"
>
> Alan Turing, [Computing Machinery and Intelligence](https://courses.cs.umbc.edu/471/papers/turing.pdf), 1950

Build a simple "child machine", he said, and then teach it. He had tried it himself with rewards and punishments. He admitted that his teaching method was "too unorthodox for the experiment to be considered really successful". The rest of this series is about that one suggestion.

## 1956: a summer school names the field

In the summer of 1956 a workshop at Dartmouth College gave the field its name. Four people had asked for the money a year before: John McCarthy, Marvin Minsky, Nathaniel Rochester and Claude Shannon. Their proposal is usually given as the first use of the words "artificial intelligence".

> [!PAPER] McCarthy, Minsky, Rochester and Shannon (1955), A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence · page 2
> [![The first paragraph of the Dartmouth proposal, with the conjecture that every aspect of learning or any other feature of intelligence can in principle be so precisely described that a machine can be made to simulate it highlighted](/img/writings/history/h-dartmouth.png)](/img/writings/history/h-dartmouth.png)
>
> **What it says:** the authors propose a 2 month, 10 man study. It rests on a guess that "every aspect of learning or any other feature of intelligence" can be described so precisely "that a machine can be made to simulate it".
>
> **What it means:**
>
> If you can describe thinking, you can program it. The same page lists "Neuron Nets" as one topic among seven. So two roads were open from the first day. On one, people write the description. On the other, the machine learns it. For about thirty years, most of the money went to the first road.

## 1958: the perceptron learns

### A psychologist with a different question

Frank Rosenblatt was a psychologist at the Cornell Aeronautical Laboratory in Buffalo. He did not begin with logic. He began with memory: in what form does a brain keep what it has seen?

Some people thought of stored pictures. Rosenblatt took the other side. [His 1958 paper](https://homepages.math.uic.edu/~lreyzin/papers/rosenblatt58.pdf) says that what we keep "must somehow be stored as a preference for a particular response". Nothing is filed. Connections change, and the next answer comes out different.

He also said why he left logic behind. Brains are wired partly by chance, and no two are the same. So he used the mathematics of probability, which can describe a system whose exact wiring nobody knows.

On 7 July 1958 he and the US Office of Naval Research showed the idea to the press. An IBM 704, a computer the size of a room, got punch cards marked on the left or on the right. [After 50 trials](https://news.cornell.edu/stories/2019/09/professors-perceptron-paved-way-ai-60-years-too-soon) it had taught itself to tell them apart. That first perceptron was a program. The machine made of wires, the **Mark I Perceptron**, came after it.

<figure><img src="/img/writings/history/img-mark1.png" alt="A labelled photograph of the Mark I Perceptron: a camera on a stand in front of racks of wiring, with labels for the sensory units, the association units, the response panel and the plugboard" loading="lazy" /><figcaption>The Mark I Perceptron, Figure 2 of its operators' manual of 15 February 1960. The camera on the left is its eye. Picture credited to John C. Hay and Albert E. Murray, public domain, via Wikimedia Commons.</figcaption></figure>

### One neuron with knobs

> [!DEFINITION] Weight and bias
> A **weight** is a number that says how much one input matters. A positive weight pushes the output up, and a negative weight pushes it down. The **bias** is one extra number that moves the threshold, so the neuron fires more or less easily.

Go back to the switch with a threshold of 2. Instead of asking "are there 2 signals?", you can subtract a little less than 2 and ask "is anything left?". That is the bias. And some inputs may matter more than others. That is the weights. In Python the whole neuron is two lines:

```python
score = w1 * x1 + w2 * x2 + b
y = int(score > 0)
```

For any number of inputs, mathematics writes it like this:

$$
y = \begin{cases} 1 & \text{if } \sum_{i} w_i x_i + b > 0 \\ 0 & \text{otherwise} \end{cases}
$$

Here $$x_i$$ is input number $$i$$, and $$w_i$$ is its weight. The sign $$\sum_i$$ says: multiply each input by its weight, and add the results. Then add the bias $$b$$. The output $$y$$ is 1 when the total is above zero, and 0 when it is not.

Take two inputs, with $$w_1 = w_2 = 1$$ and $$b = -1.5$$. For the input $$(1, 1)$$ the total is $$1 + 1 - 1.5 = 0.5$$, so $$y = 1$$. For $$(1, 0)$$ the total is $$1 - 1.5 = -0.5$$, so $$y = 0$$.

This perceptron computes AND. We chose the numbers by hand, as people did in 1943. They also have a shape. The places where the total is exactly 0 form a straight line. On one side the neuron says 1, on the other side 0.

### The rule that turns the knobs

Now comes the new part. Show the machine an example. If its answer is right, leave it alone. If it is wrong, move each weight a little in the direction that would have helped.

$$
w_i \leftarrow w_i + \eta\,(t - y)\,x_i
$$

The arrow means "replace with". The letter $$t$$ is the correct answer. The symbol $$\eta$$ (eta) is the **learning rate**, a small number that sets the size of a step.

The error $$(t - y)$$ is $$+1$$ if the machine said 0 and should have said 1. It is $$-1$$ in the opposite case, and 0 when the answer is right. The last factor, $$x_i$$, protects inputs that were off. They had no part in the mistake, so their weights stay. The bias follows the same rule, with $$x_i$$ replaced by 1.

Start with all weights and the bias at 0, and $$\eta = 1$$. Show $$(1, 1)$$ with the answer $$t = 1$$. The total is 0, which is not above 0, so $$y = 0$$ and the error is $$+1$$. Both weights and the bias become 1. Show $$(1, 1)$$ again: the total is 3, and the answer is right.

{{SK:h1_rule|The whole method. Under this rule, a right answer changes nothing. All the learning comes from mistakes.}}

<details><summary>Try it: now show (0, 0), where the answer should be 0. What happens?</summary>

The total is the bias, which is 1. So the machine says 1, and that is wrong. Both inputs are off, so both weights stay. Only the bias falls, from 1 to 0. But now look again: has it kept everything that it knew? Each correction can disturb an earlier one.
</details>

> [!WARNING] A common mix-up
> This is the learning rule in its short modern form. The perceptron of 1958 had a layer of fixed random connections between the eye and the weights that learn. Only the last layer learned. The paper of 1958 also tried several ways to reward and correct it.

### Run it: the cards of July 1958

We wrote the rule in a few lines of Python and gave it two jobs. The first is the AND table. The second copies the spirit of the public demonstration. Each card has 20 by 20 dots, with one small square mark in the left half or the right half. For the machine, a card is a list of 400 numbers: 1 for a dark dot and 0 for a white one.

[![Terminal: the perceptron learns AND in 6 rounds. Then it learns to sort marked cards, from 48.0 to 97.7 percent right](/img/writings/history/h1_perceptron-run.png)](/img/writings/history/h1_perceptron-run.png)

Look at the AND table first. The rule does not walk straight to the answer. It makes 1 mistake, then 3, then 3 again, and in round 6 it makes none. Nobody told it the weights 2 and 1 and the bias $$-2$$. They are also different from ours, and just as good.

You can watch the rule at work on the AND table.

{{SCENE:ds_h1_plane|The total of one neuron, drawn as a tilted sheet over the four inputs of the AND table. Where the sheet crosses height 0, it makes the straight border between yes and no. Press "Learned" and watch each mistake tilt or move the sheet, until round 6 has none.}}

{{FIG:h1_cards|New cards that our perceptron sorts correctly, against the number of cards it has seen. It starts at chance. After 50 cards it is right 94% of the time. Mean of 200 perceptrons.}}

The three things from the start are all here. The **model** is one neuron with 400 weights. The **data** are marked cards with answers. The **compute** is many small corrections. The test uses freshly drawn cards. Only 238 different cards exist, so some of them look like a card from the training.

This is our own small copy. We do not have the cards of 1958 or the exact program, so the numbers say nothing about Rosenblatt's machine. They show only that the rule is strong enough for such a job.

### A promise with an "if"

Rosenblatt and others later proved a surprising fact about the rule. If one straight line can separate the two groups, the rule finds such a line after a finite number of corrections. This is the **perceptron convergence theorem**. A machine with a proof that it will learn was something new.

The newspapers heard something else. Rosenblatt himself wrote of "a machine capable of perceiving, recognizing and identifying its surroundings without any human training or control". *The New York Times* reported that the Navy expected the machine to walk, talk, see, write and be conscious.

The trouble was hidden in the word "if". What happens when no straight line can do the job?

## What came of it, and what may come next

Look inside a language model of 2026, and the sum $$\sum_i w_i x_i$$ is still there, billions of times. Three things changed: the sharp step became a smooth curve, one layer became many, and the rule for the weights became a better one. The next pages tell how.

The link to the brain grew weaker. Real neurons send pulses in time, and no one has shown that they learn with the rules that we use in computers. How a brain decides which connection to change is still an open question.

> [!NOTE] A thought
> McCulloch wanted to understand people, and he helped to start an industry. Turing wanted to end an argument, and he started a longer one. I find it useful that neither was trying to build a product. A good question can be worth more than a good plan, if somebody stays busy with it for a lifetime.

> [!TAKEAWAYS]
> - In 1943 McCulloch and Pitts described a brain cell as a switch with a threshold. Nets of such cells can compute logic, but a person had to set every connection.
> - In 1950 Turing proposed to teach a simple "child machine" instead of writing an adult mind.
> - In 1955 the Dartmouth proposal used the name "artificial intelligence", and most researchers chose to write rules by hand.
> - In 1958 Rosenblatt's perceptron changed its own weights after each mistake.
> - The rule has a proof behind it, but only for problems that one straight line can solve.

## Check yourself

<details><summary>What could a perceptron of 1958 do that a neuron of 1943 could not?</summary>

It could find its own weights from examples. The neuron of 1943 had to be set by a person.
</details>

<details><summary>A perceptron has weights 1 and 1 and bias −0.5. What does it compute?</summary>

For (0, 0) the total is −0.5, so the output is 0. For (1, 0) and (0, 1) it is 0.5, and for (1, 1) it is 1.5, so the output is 1. That is OR.
</details>

<details><summary>The weights are 0, 0 and the bias is 0. The input is (1, 0) and the correct answer is 1. What does the rule do, with learning rate 1?</summary>

The total is 0, so the output is 0 and the error is +1. The first weight becomes 1 and the bias becomes 1. The second weight stays 0, because its input was off.
</details>

<details><summary>Why did Turing prefer a child machine to an adult machine?</summary>

He hoped that a child's mind has little built-in structure, so that it is easy to program. Education then does the rest of the work.
</details>

Next, the "if" comes due: [A Limit, a Chatbot and Two Winters](history-a-limit-and-two-winters.md).

<!--PAGE
slug: history-a-limit-and-two-winters
title: "A Limit, a Chatbot and Two Winters"
description: "1966 to about 1990: a program that only seemed to understand, a small table that one neuron can never learn, and two times when the money and the hope ran out."
-->

"Men are all alike," somebody types. "IN WHAT WAY," the computer answers. It is a conversation printed in a computer science journal in January 1966. The computer understood none of it.

[The perceptron](from-neuron-to-opus.md) had promised a machine that learns. This page tells what happened to that promise. The short version is often "one book killed it". The real story has more people, more money and a better lesson.

> [!TIP] The whole page in one minute
> One neuron can only draw one straight line, and many problems need more. Nobody had a good general way to train more layers, and the money went to hand-written rules. The rules worked in small worlds and broke in the large one. Twice, the hope and the funds collapsed. Such a time is called an **AI winter**.

## 1966: ELIZA, a mirror that talks

Joseph Weizenbaum worked at MIT, on a computer that many people could use at once from typewriters. He wanted to study typed conversation between a person and a machine. But a real conversation needs knowledge of the world, and his program had none.

His way out was clever. Which kind of talker may know almost nothing and still sound sensible? A certain kind of psychiatrist. Tell one "I went for a long boat ride", and the reply "Tell me about boats" sounds wise.

You do not conclude that the doctor has never heard of boats. Weizenbaum explains this choice [in his paper](https://web.stanford.edu/class/cs124/p36-weizenabaum.pdf). The name ELIZA comes from the flower seller in the play *Pygmalion*, who is taught to speak.

<figure><img src="/img/writings/history/img-eliza.png" alt="A terminal screen with a conversation between ELIZA and a user, starting with Men are all alike" loading="lazy" /><figcaption>A conversation with a modern copy of ELIZA (Norbert Landsteiner, 2005), using the opening lines from Weizenbaum's 1966 paper. Public domain, via Wikimedia Commons.</figcaption></figure>

### Run it: a chatbot in five rules

ELIZA looks for a keyword, cuts the sentence at that place, and puts the pieces into a ready-made answer. It swaps "my" for "your" on the way. We wrote a very small one, with five rules of our own.

[![Terminal: a small ELIZA with five rules answers six sentences, among them I am a teapot made of Tuesday](/img/writings/history/h1_eliza-run.png)](/img/writings/history/h1_eliza-run.png)

Read the second line from the user: "My computer never listens to me." The answer, "CAN YOU THINK OF A SPECIFIC EXAMPLE?", is not bad at all. Now read the last one. A teapot made of Tuesday gets the same calm interest. Weizenbaum's program had far more rules than ours, but it was the same kind of thing. Some of his test users were "very hard to convince that ELIZA [...] is not human", he wrote.

> "ELIZA shows, if nothing else, how easy it is to create and maintain the illusion of understanding, hence perhaps of judgment deserving of credibility. A certain danger lurks there."
>
> Joseph Weizenbaum, [ELIZA](https://web.stanford.edu/class/cs124/p36-weizenabaum.pdf), Communications of the ACM, January 1966

Keep that sentence. It is sixty years old, and every builder of a chatbot still has to answer it.

A person wrote each of ELIZA's rules. Could one neuron find even a small rule by itself, from examples?

## The table that one neuron cannot learn

Now back to the perceptron and its "if". Draw the four possible inputs of a two-input table as the corners of a square. For AND, only the corner $$(1, 1)$$ is a "yes". One straight line cuts it off from the other three.

Now take **XOR**: one or the other, but not both. The "yes" corners are $$(1, 0)$$ and $$(0, 1)$$. They sit on opposite corners. Join the two "yes" corners with a line, and join the two "no" corners. The lines cross in the middle. So no straight cut can put one pair on each side.

{{SK:h1_xor|AND needs one line. For XOR, every single line leaves at least one corner on the wrong side.}}

> [!DEFINITION] Linearly separable
> A set of examples is linearly separable when one straight line can split the "yes" from the "no". With three inputs the line becomes a flat plane, and with more inputs its relative in more dimensions.

<details><summary>The same proof with algebra</summary>

Suppose that weights $$w_1$$, $$w_2$$ and a bias $$b$$ could compute XOR. The neuron says 1 when its total is above zero. So the four corners demand:

$$
b \le 0, \qquad w_1 + b > 0, \qquad w_2 + b > 0, \qquad w_1 + w_2 + b \le 0
$$

From left to right, these are the inputs $$(0,0)$$, $$(1,0)$$, $$(0,1)$$ and $$(1,1)$$. Add the two in the middle: $$w_1 + w_2 + 2b > 0$$. Now take the last one away from it, and $$b > 0$$ must be true. But the first one says $$b \le 0$$. Both cannot hold, so no such weights exist.
</details>

Try it with numbers. Let $$w_1 = w_2 = 1$$ and $$b = -0.5$$. Three corners are right: the totals are $$-0.5$$, $$0.5$$ and $$0.5$$. The corner $$(1, 1)$$ gives $$1.5$$, and the neuron says yes where it should say no. Repair that corner, and another one breaks.

Let a wall try it, one place after the other.

{{SCENE:ds_h1_cut|A wall looks for one straight cut that puts all tall posts (yes) on one side. It finds one for AND and for OR. Press "XOR": of 24 cuts, none gets more than three of the four posts right.}}

### Run it: watch the rule go round in circles

We gave the perceptron rule two tables. OR is separable. XOR is not.

[![Terminal: OR is learned in 4 rounds, XOR still has 4 mistakes after 1,000 rounds. Below, a count of tables for 1 to 4 inputs](/img/writings/history/h1_xor-run.png)](/img/writings/history/h1_xor-run.png)

OR is done after 4 rounds. On XOR the rule soon walks in a circle. After 1,000 rounds it still makes 4 mistakes in each round. Here is round 3, one example at a time. It starts with $$w_1 = -1$$, $$w_2 = 0$$ and $$b = 1$$:

| Input | It says | Correct | New $$w_1$$, $$w_2$$, $$b$$ |
|---|---|---|---|
| (0, 0) | 1 | 0 | −1, 0, 0 |
| (0, 1) | 0 | 1 | −1, 1, 1 |
| (1, 0) | 0 | 1 | 0, 1, 2 |
| (1, 1) | 1 | 0 | −1, 0, 1 |

Every answer was wrong, and every mistake changed the machine. After four changes it is exactly where it started. The rule is not weak here. There is nothing to find.

Is XOR a rare bad case? The lower half of the picture counts all possible yes/no tables. Two inputs have 4 corners, and each corner can be yes or no. That makes $$2 \times 2 \times 2 \times 2 = 16$$ tables, and one neuron can compute 14. The two that fail are XOR and its opposite.

Four inputs have 16 corners, so there are $$2^{16} = 65{,}536$$ tables. The share that one neuron can compute falls very fast.

{{FIG:h1_tables|The share of yes/no tables that one neuron can compute. We counted 1 to 4 inputs ourselves. The last bar is drawn wider than it should be, so that you can see it. The value for 5 inputs is from sequence A000609 of the On-Line Encyclopedia of Integer Sequences.}}

This is a count of every table, and most of them are random noise that nobody wants to learn. Still, it shows how special the separable problems are.

## 1969: the book

Marvin Minsky and Seymour Papert, both at MIT, worked out the limits of such machines with great care. Their work went round as drafts in the middle of the 1960s. It came out as the book *Perceptrons* in 1969. XOR is only the simplest case.

Their machines could first compute fixed features of the picture, and then weigh them. With the right feature, even XOR becomes easy. So they asked what happens when each feature may look at only a few points. Then some questions stay out of reach, for example whether a drawn figure is in one piece.

Everybody in the field knew that more layers could do more. Two extra neurons in the middle solve XOR. One says "only the first input is on", the other says "only the second is on", and the output is OR of the two. The problem was how to train them.

> [!DEFINITION] Hidden layer
> A layer of neurons between the input and the output. The data does not say what its values should be. The network must find useful values by itself.

Here is the difficulty. When the answer is wrong, the rule of 1958 corrects the weights that touch the answer. But which hidden neuron was to blame? A hard switch gives no hint, because a small change of a weight usually changes nothing at all.

Minsky and Papert did not prove that many layers must fail. They wrote that it was an important problem to check "our intuitive judgement that the extension is sterile". It was a guess, and it was labelled as one. Many readers heard a verdict.

### Did the book end the first wave?

The historian Mikel Olazaran interviewed the people who were there. [His study](https://gwern.net/doc/ai/nn/1996-olazaran.pdf) changes the usual story in three ways.

- **The money had moved earlier.** From the early 1960s the US agency ARPA chose to support the hand-written kind of AI. It turned down requests for neural networks.
- **The sums were unequal.** One official recalled that the Office of Naval Research had 40,000 to 50,000 dollars for such work. ARPA could give hundreds of thousands, or even millions.
- **The work never stopped.** In the 1970s Teuvo Kohonen, Shun-ichi Amari, Kunihiko Fukushima, Stephen Grossberg and others continued, mostly outside AI.

There is more from outside the English-speaking world. In Ukraine, Alexey Ivakhnenko and his group trained networks with several layers from 1965 on, [one layer at a time](https://people.idsia.ch/~juergen/deep-learning-history.html). Few people in the West used their method.

Rosenblatt did not see the return of his idea. He [drowned in a sailing accident](https://news.cornell.edu/stories/2019/09/professors-perceptron-paved-way-ai-60-years-too-soon) on his 43rd birthday, in 1971.

## 1973: the first winter

The other road, hand-written symbols and logic, had its own trouble. Its programs did well in small, clean worlds. In larger ones, the number of possibilities exploded.

Picture a program that looks ahead in a game with 10 choices at each turn. Two turns ahead there are $$10 \times 10 = 100$$ ways to play. Ten turns ahead there are $$10^{10}$$, ten billion. Clever programs can skip many of them, but the growth stays. This is the **combinatorial explosion**. A program that is good at the small example tells you little about the large one.

In Britain, the Science Research Council asked the mathematician Sir James Lighthill for an outside opinion. He finished his report in July 1972, and it was published early in 1973. He named the combinatorial explosion as a general cause of the disappointments, and he was blunt:

> "In no part of the field have the discoveries made so far produced the major impact that was then promised."
>
> Sir James Lighthill, [Artificial Intelligence: A General Survey](http://www.chilton-computing.org.uk/inf/literature/reports/lighthill_report/p001.htm), 1972

The archive that keeps the report says that it "provoked a massive loss of confidence in AI by the academic establishment in the UK". That loss [lasted for almost a decade](http://www.chilton-computing.org.uk/inf/literature/reports/lighthill_report/overview.htm). Not everyone agreed. The report was printed together with replies, and the BBC broadcast a debate about it in 1973.

## The 1980s: write down what the expert knows

AI came back with a more modest plan. Forget general intelligence. Take one narrow job, sit down with the best expert, and write the knowledge as IF-THEN rules.

> [!DEFINITION] Expert system
> A program that makes decisions from a large set of rules written by people. A rule in this style: "IF the infection is in the blood AND the organism is rod-shaped THEN suggest drug X".

{{SK:h1_rules|Two roads. Rules can be read and checked by a person, but each new kind of exception needs another one. Examples are cheaper to add, but the weights are hard to read.}}

### Why it worked in narrow jobs

MYCIN was built at Stanford in the 1970s. It gave advice on infections and antibiotics. In [one careful test](https://people.dbmi.columbia.edu/shortliffe/Buchanan-Shortliffe-1984/Chapter-31.pdf), eight specialists judged treatments for ten real cases of meningitis. They did not know which ones came from a computer.

{{FIG:h1_mycin|Each bar counts the ratings "acceptable", out of 80 (8 judges, 10 cases). MYCIN got 52, or 65%. The five specialists of the medical school got 34 to 50. Source: Table 31-1 of Buchanan and Shortliffe (1984).}}

Look at the scale as well as the winner. Even the best got only 65%, because the experts often disagreed with each other. And ten cases are few.

Industry came next. A computer from Digital Equipment Corporation had many parts that had to fit together. In 1980 [John McDermott described R1](https://cdn.aaai.org/AAAI/1980/AAAI80-076.pdf), later called XCON, which checked each order and planned the layout. It had 772 rules.

In a test with 50 orders, experts found 12 wrong pieces of knowledge. The rules were corrected, and all 50 then came out right. From January 1980 it did real work.

### Why more rules became a burden

Notice how R1 was repaired. An expert found a wrong case, and a person changed a rule. That works for 12 errors. One rule can cover many cases. But the real world keeps sending exceptions that no rule expected, and old and new rules begin to disturb each other.

The machines had a problem too. Companies such as Symbolics sold special computers for Lisp, the language of most AI programs. In 1988 a Symbolics machine cost 36,000 to 125,000 dollars. A general workstation from Sun started at 14,000 dollars and [ran Lisp well enough](https://ocw.mit.edu/courses/6-933j-the-structure-of-engineering-revolutions-fall-2001/30eb0d06f5903c7a4256d397a92f6628_Symbolics.pdf).

<figure class="narrow"><img src="/img/writings/history/h1-symbolics.jpg" alt="A Symbolics 3640 computer, a beige cabinet with its keyboard and screen on top" loading="lazy" /><figcaption>A Symbolics 3640 Lisp machine, at a computer festival in 2001. Photo: Retro-Computing Society of Rhode Island, CC BY-SA 3.0, via Wikimedia Commons.</figcaption></figure>

{{FIG:h1_symbolics|Product income of Symbolics in the financial years 1986, 1987 and 1988. In two years it fell by 45%. Source: a 2001 MIT case study of the company.}}

Symbolics later went bankrupt. Interest in expert systems cooled at about the same time. This is called the second AI winter, from about 1987 into the early 1990s. The exact years differ from one historian to another.

## What came of it, and what may come next

The two winters left a lesson that this whole series repeats. Knowledge written by hand is clear, but it does not grow by itself. Learned knowledge grows with data, but it is hard to read.

Hand-written rules did not die. They run tax software, railway signals and the safety checks around today's language models. Many modern systems join both: a learned model proposes, and a program with exact rules checks.

Some questions stay open. How do we tell real understanding from a good imitation? How can we give a learned system rules that it will never break? ELIZA raised the first question, and MYCIN's makers would recognise the second.

> [!NOTE] A thought
> Both winters came after big promises, and not after bad science. The perceptron was good work. So was MYCIN. What failed was the forecast around them. When I read a bold claim about AI now, I ask one thing. Does it still work when the world is larger than the example?

> [!TAKEAWAYS]
> - ELIZA (1966) showed that fluent answers are possible without understanding.
> - One neuron cannot compute XOR. With 4 inputs it can compute only 2.9% of all tables.
> - *Perceptrons* (1969) proved limits for one trained layer with restricted features. That more layers would fail was only a guess.
> - Money had already moved to hand-written rules before the book came out.
> - Expert systems worked in narrow jobs. They were costly to extend, and their special machines lost to cheaper ones.

## Check yourself

<details><summary>Why can no weights make one neuron compute XOR?</summary>

The corners (1, 0) and (0, 1) need totals above zero. Add the two, take away the demand of (1, 1), and the bias must be positive. But the corner (0, 0) needs a bias of zero or less.
</details>

<details><summary>Which two of the 16 tables with two inputs are impossible for one neuron?</summary>

XOR, and its opposite, which says yes when both inputs are equal.
</details>

<details><summary>A program looks ahead in a game with 20 choices at each turn. How many ways to play are there 3 turns ahead?</summary>

20 × 20 × 20 = 8,000. Six turns ahead it is already 64 million.
</details>

<details><summary>What is wrong with the sentence "Minsky and Papert proved that neural networks cannot work"?</summary>

They proved limits for machines with one layer of weights that learn, when the fixed features before it are restricted. About networks with more layers they gave an opinion and called it an intuitive judgement.
</details>

While AI had its second summer and winter, a physicist was looking for a new problem. He found the brain: [Memories in a Landscape](history-memories-in-a-landscape.md).

<!--PAGE
slug: history-memories-in-a-landscape
title: "Memories in a Landscape"
description: "1982 to 1985: a physicist who has run out of problems stores memories as valleys, and three other researchers build a network that learns by dreaming."
-->

At the end of the 1960s John Hopfield had a problem: he had run out of problems. He was a physicist who studied solids, and he was good at it. But he could no longer find questions there that suited his talents. "I was looking for a PROBLEM, not a problem," he wrote later, [as *Quanta Magazine* quotes him](https://www.quantamagazine.org/the-strange-physics-that-gave-birth-to-ai-20250430/).

He found one that was large enough. At the end of his career it stood on a slide of his Nobel lecture:

> "How mind emerges from brain is to me the deepest question posed by our humanity."
>
> John Hopfield, Nobel Prize in Physics 2024, [Nobel lecture](https://www.nobelprize.org/uploads/2025/01/hopfield-lecture.pdf), 2024

[One neuron could not even learn XOR](history-a-limit-and-two-winters.md), and the money for such work was small. Then, in the 1980s, the field came back. This page tells how physics helped. The next one tells how the hidden layers finally learned.

<figure class="narrow"><img src="/img/writings/history/h1-hopfield-photo.jpg" alt="John Hopfield, an older man in a suit, at the Nobel lectures in Stockholm" loading="lazy" /><figcaption>John Hopfield at the Nobel lectures at Stockholm University, December 2024. Photo: Jay Dixit, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

## 1982: memories in a landscape

### How the idea came

Hopfield was invited to a meeting about neuroscience, and was fascinated. In 1980 he moved to the California Institute of Technology, where he had computers to play with. [The Nobel committee's account](https://www.nobelprize.org/uploads/2024/11/popular-physicsprize2024-3.pdf) says what he brought along: the physics of magnets.

In a magnet, each atom is a tiny magnet too, and it pulls on its neighbours. Nobody gives orders. Still, the atoms settle together into a pattern. Hopfield asked whether neurons could do the same, and whether the pattern could be a memory.

Think of the first three notes of a song you know. The rest comes by itself. You did not look it up under a number, as a computer does. A piece of the memory brought back the whole.

> [!PAPER] Hopfield (1982), Neural networks and physical systems with emergent collective computational abilities · abstract · page 1
> [![The abstract of the 1982 paper, with the words correctly yields an entire memory from any subpart of sufficient size marked](/img/writings/history/h1-hopfield.png)](/img/writings/history/h1-hopfield.png)
>
> **What it says:** the model is a memory "which correctly yields an entire memory from any subpart of sufficient size".
>
> **What it means:**
>
> "Any subpart of sufficient size" is the three notes of the song. "Collective" is the key word of the title. No single neuron holds the memory. It is spread over all the connections, so the network still works when a few of them fail.

{{SK:h1_valley|Every possible state of the network is a place in the landscape. The stored memories are the valleys. A damaged memory starts on a slope and rolls down.}}

### The mathematics of a valley

> [!DEFINITION] Hopfield network
> A network in which every neuron connects to every other neuron, equally strongly in both directions. Each neuron is $$+1$$ (on) or $$-1$$ (off). Neurons are updated one at a time until nothing changes.

<figure class="narrow"><img src="/img/writings/history/img-hopfield.png" alt="A diagram of a Hopfield network with four neurons, each feeding its output back to the inputs of all the others" loading="lazy" /><figcaption>A Hopfield network with four neurons. Every output feeds back into every other neuron. Diagram by Deditos, CC BY-SA 3.0, via Wikimedia Commons.</figcaption></figure>

To store one pattern, make neurons that agree help each other, and neurons that disagree hold each other down. For several patterns, add the part from each one:

$$
w_{ij} = \frac{1}{N} \sum_{p} s_i^{p} \, s_j^{p} \quad (i \neq j), \qquad w_{ii} = 0
$$

Here $$w_{ij}$$ is the connection between neurons $$i$$ and $$j$$. The number $$s_i^p$$ is the value of neuron $$i$$ in pattern $$p$$, and $$N$$ is the number of neurons. This is close to Hebb's guess of 1949: cells that are active together get a stronger link.

To recall, each neuron looks at the others and follows the majority, weighted by the connections:

$$
s_i \leftarrow \begin{cases} +1 & \text{if } \sum_j w_{ij} s_j > 0 \\ -1 & \text{if } \sum_j w_{ij} s_j < 0 \end{cases}
$$

If the sum is exactly 0, the neuron stays as it is. And the height of the landscape is the **energy**:

$$
E = -\frac{1}{2} \sum_{i} \sum_{j} w_{ij} \, s_i \, s_j
$$

The sum goes over all pairs. Each pair appears twice, which is why there is a $$\frac{1}{2}$$. A positive connection wants two equal values, and a negative one wants two opposite values. Each pair that gets what it wants makes $$E$$ lower.

Hopfield's point was that each flip by the rule can only lower $$E$$. There are only so many states, so the network must come to rest in a valley.

<details><summary>Why a flip always lowers the energy</summary>

Let $$u_i = \sum_j w_{ij} s_j$$ be what neuron $$i$$ hears from the others. Flip it from $$s_i$$ to $$-s_i$$. Only the pairs with neuron $$i$$ change, and the energy changes by

$$
\Delta E = 2 \, s_i \, u_i
$$

The rule flips a neuron only when $$s_i$$ and $$u_i$$ have opposite signs. So $$\Delta E$$ is below zero. This needs equal weights in both directions and no link from a neuron to itself. In the example that comes next, it gives $$2 \times (-1) \times 2 = -4$$.
</details>

**By hand.** Take three neurons and the pattern $$(+1, +1, -1)$$. To keep the numbers whole, leave out the factor $$\frac{1}{N}$$. Then $$w_{12} = 1$$, $$w_{13} = -1$$ and $$w_{23} = -1$$.

Now damage the second neuron: $$(+1, -1, -1)$$. The three pairs give $$-1$$, $$+1$$ and $$-1$$, which add up to $$-1$$, so $$E = 1$$.

Update neuron 2. Its sum is $$1 \times 1 + (-1) \times (-1) = 2$$, so it turns to $$+1$$. All three pairs now give $$+1$$, and $$E = -3$$. The memory is whole again, and the energy went down.

### Run it: repair a letter

We stored three letters of 10 by 10 dots in one network of 100 neurons. Then we flipped 25 dots of the H, a quarter of the picture.

[![Terminal: a letter H with 25 wrong dots is repaired completely. A table shows how recall fails as more patterns are stored](/img/writings/history/h1_hopfield-run.png)](/img/writings/history/h1_hopfield-run.png)

The left picture is hard to read even for you. The network brings back every dot. It needed 25 flips, and the energy fell at each one.

The lower table is a different test. Here nothing is damaged. We start at a stored pattern and see if the network keeps it. With 15 patterns, 68% stay perfect, and 88% keep all but a few dots. So "it works" depends on what you call a success.

Now ask for too much. Hopfield found by experiment that about $$0.15\,N$$ random patterns fit before the errors become severe. For 100 neurons that is 15. It is a rough limit: some errors come earlier.

{{FIG:h1_capacity|Our network of 100 neurons with random patterns. We start at a stored pattern and see if it stays. Around 15 patterns the trouble begins. At 30, only 1% of the patterns stay perfect, although most dots are still right. Hopfield's own network used 0 and 1 in place of −1 and +1, and it failed somewhat earlier.}}

Repair is not guaranteed even with few patterns. The start must lie on the slope of the right valley. Turn every dot of a pattern around, and the energy is the same. So each memory has a false twin. And when many valleys crowd together, the network can rest in a mixture that nobody stored. It has no way to warn you.

Here is that landscape for two memories, calculated from the energy formula.

{{SCENE:ds_h1_valley|The energy of a network of 100 neurons with two stored memories. Low corners are places of rest. With 25 wrong dots the ball rolls back to memory A. Try 75 wrong dots, or the mixture, and see where it ends.}}

### Who was first?

Hopfield did not start from nothing. In 1972 Shun-ichi Amari in Japan had [already published](https://doi.org/10.1109/t-c.1972.223477) a network of this kind that learns patterns. Some people say "Amari-Hopfield network" for this reason. What Hopfield added was the energy, in a form that physicists knew. It brought many of them into the field.

## 1983 to 1985: a network that dreams

Geoffrey Hinton wanted to know how the brain works. He had tried physiology, physics, philosophy and psychology, and for a while he [worked as a carpenter](https://learn.deeplearning.ai/specializations/deep-learning/lesson/yeck9/geoffrey-hinton-interview). In Britain, he recalled, neural networks were "regarded as kind of silly". In California he met people who did not think so.

With Terrence Sejnowski, a former student of Hopfield, and David Ackley, he gave Hopfield's network another job. It should not only store pictures. It should find the causes behind them. For that it needed hidden neurons, and it needed some luck. A Hopfield network only rolls downhill, so it can get stuck in a poor valley. Theirs was allowed to climb now and then, by chance.

How often? They took the answer from the physics of gases, from Ludwig Boltzmann. So they called it the **Boltzmann machine**. After a while, the chance to find the network in a state depends only on the energy of that state:

$$
P(\text{state}) = \frac{e^{-E(\text{state})/T}}{\sum_{\text{all states}} e^{-E/T}}
$$

$$E$$ is the energy and $$T$$ is the temperature, a knob for the amount of chance. The sum below makes all the chances add up to 1. Take two states with energies 0 and 1, and $$T = 1$$. Their shares are $$1$$ and $$e^{-1} \approx 0.37$$.

So the low state has the chance $$1 / 1.37 \approx 0.73$$, and the high one has $$0.27$$. One neuron at a time uses the same numbers. If switching on would cost 1 unit of energy, it still switches on 27% of the time.

Learning had two phases. Here a neuron is 1 (on) or 0 (off). Some neurons are **visible** and hold the data, and the others are hidden. In the first phase, the visible neurons are fixed to real data, and neurons that are on together get a stronger link.

In the second, the network runs freely and makes up its own data. Hinton calls this dreaming. Now neurons that are on together get a weaker link:

$$
\Delta w_{ij} = \eta \, \big( p_{ij}^{\text{data}} - p_{ij}^{\text{dream}} \big)
$$

$$\Delta w_{ij}$$ is the change of one connection, and $$\eta$$ is a small step size. The two $$p$$ say how often neurons $$i$$ and $$j$$ are on together. If that is 0.7 with data and 0.4 in dreams, and $$\eta = 0.1$$, the link grows by 0.03. When the dreams match the world, the change is zero.

{{SK:h1_dream|The two phases. The first makes the network believe what it sees. The second makes it doubt what it dreams.}}

> "We decided we were going to get the Nobel Prize in physiology or medicine. It never occurred to us that if it wasn't how the brain works, we could get the Nobel Prize in physics."
>
> Geoffrey Hinton, Nobel Prize in Physics 2024, [Nobel lecture (transcript by The Singju Post)](https://singjupost.com/transcript-of-nobel-prize-lecture-geoffrey-hinton-nobel-prize-in-physics-2024), 2024

The machine was beautiful and, in his words in the same lecture, "much too slow". For each small step of learning, the network had to run until its chances settled, and then long enough to count.

## What came of it, and what may come next

The landscape is still in use. In 2020 a group in Austria [studied a modern Hopfield network](https://arxiv.org/abs/2008.02217). Its update is the same as the attention step of a Transformer. So recall from a landscape and attention turn out to be close relatives.

The Boltzmann machine had a second life too. Around 2006, a simpler form of it helped to prepare deep networks for training, one layer at a time. Hinton compared this in his Nobel lecture to an enzyme: it starts a change, and then you do not need it any more. [The quiet years](history-the-quiet-years-and-deep-learning.md) tells that part.

The scale is the other surprise. Hopfield worked with 30 neurons, which have 435 connections. His computer was too slow to do much with 100. The Nobel committee compares that with today's language models, which can have more than a trillion.

One hope is still open. Hinton said in the same lecture that he still expects sleep to be part of the answer when we understand how the brain learns.

> [!NOTE] A thought
> Hopfield brought a good tool from another field and looked for a large enough question. I think that many fields wait for such a visitor. It also takes courage: he left the place where he was already an expert.

> [!TAKEAWAYS]
> - Hopfield (1982) stored memories as valleys of an energy. A damaged pattern can roll down to the whole one, if it starts close enough.
> - Each flip lowers the energy, so the network always comes to rest. It may rest in a false memory.
> - Near 0.15 N random patterns in N neurons, the errors become severe.
> - Amari described a learning network of this kind in 1972, ten years earlier.
> - The Boltzmann machine (1985) added hidden neurons and chance. It learns until its dreams look like the data, and it is slow.

## Check yourself

<details><summary>Why does a Hopfield network always come to rest?</summary>

Each flip by the rule lowers the energy, and there is a limited number of states. So it cannot go down for ever.
</details>

<details><summary>How many random patterns can you store in 1,000 neurons, by Hopfield's estimate?</summary>

About 0.15 × 1,000 = 150, before the errors become severe.
</details>

<details><summary>Two neurons are on together 50% of the time with data and 80% of the time in dreams. What happens to their link, with a step size of 0.1?</summary>

The change is 0.1 × (0.5 − 0.8) = −0.03. The link becomes weaker, so the network dreams of this pair less often.
</details>

<details><summary>What moves when a Hopfield network recalls a memory: the neurons or the connections?</summary>

The neurons. The connections were set when the patterns were stored, and they stay fixed during recall.
</details>

A network can now store and dream. But can it learn a task, such as the XOR table that stopped the perceptron? [Neural Networks Learn Again](history-neural-networks-learn-again.md).

<!--PAGE
slug: history-neural-networks-learn-again
title: "Neural Networks Learn Again"
description: "1986 to 1989: an old rule of calculus finally trains the hidden layers, XOR falls, and a network reads handwritten digits from real mail."
-->

In early 1982, three people in San Diego worked on a stubborn question. A network gives a wrong answer. Which of the neurons in the middle should change, and by how much?

They were David Rumelhart, Geoffrey Hinton and Ronald Williams. Their answer was published in *Nature* on 9 October 1986. It is the method that trains almost every large model today. It was also not new, and that is part of the story.

[The perceptron](history-a-limit-and-two-winters.md) could only correct the weights that touch the answer. [Hopfield's network](history-memories-in-a-landscape.md) could store, but it did not learn a task. This page shows how the hidden layers learned.

## The loss and the step downhill

First we need two ideas that every later model in this series uses.

> [!DEFINITION] Loss
> A number that measures how wrong a model is on its data. An example is the squared difference between its answer and the true answer. To train a model is to make its loss small.

> [!DEFINITION] Gradient descent
> A way to make the loss small, step by step. Find the direction in which the loss rises fastest. This direction is the **gradient**. Take a small step the other way, and repeat.

It is like walking down a hill in thick fog. You cannot see the valley, but you feel the slope under your feet. This is a different landscape from Hopfield's:

| | Hopfield's recall | Gradient descent |
|---|---|---|
| What moves | the neurons | the weights |
| What should fall | the energy | the loss |
| What you get | an old memory | a better model |

$$
w \leftarrow w - \eta \, \frac{\partial L}{\partial w}
$$

$$L$$ is the loss, and $$\eta$$ sets the size of the step. The **derivative** $$\frac{\partial L}{\partial w}$$ says how much the loss changes when $$w$$ changes a tiny bit. Suppose somebody tells you that the derivative is 6. If $$w = 2$$ and $$\eta = 0.05$$, the new weight is $$2 - 0.05 \times 6 = 1.7$$.

One more change was needed. The hard switch of 1943 has no slope: it is flat, then it jumps. The networks of the 1980s used the **sigmoid**, a smooth S-curve that turns any number into a value between 0 and 1. Such a curve is called an **activation function**.

Now a tiny change of a weight gives a tiny change of the answer, and we can measure it. (Later networks use curves with a corner. That works too, as long as there is a useful slope.)

## The chain rule, one link at a time

How much did a weight deep inside the network add to the mistake? Think of gears. One turn of A makes 2 turns of B, and one turn of B makes 3 turns of C. So one turn of A makes 6 turns of C. To see how the first affects the last, multiply the links on the way.

{{SK:h1_gears|The chain rule is a row of gears. Each link has its own number, and the numbers multiply.}}

Take the smallest network with something in the middle. We leave out the sigmoid here, so that the chain is easy to see.

The input $$x$$ makes a hidden value $$h = w_1 x$$. That makes the output $$y = w_2 h$$. The loss is $$L = (y - t)^2$$, where $$t$$ is the true answer. For the first weight we multiply three links:

$$
\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial h} \cdot \frac{\partial h}{\partial w_1} = 2(y - t) \cdot w_2 \cdot x
$$

The first factor says how the loss reacts to the output. The slope of a square $$u^2$$ is $$2u$$, and here $$u = y - t$$. The second says how the output reacts to the hidden value. The third says how the hidden value reacts to the weight.

Now with numbers. Let $$x = 1$$, $$w_1 = 2$$, $$w_2 = 3$$ and $$t = 5$$.

| Step | Calculation | What it says |
|---|---|---|
| Forward | $$h = 2 \cdot 1 = 2$$, then $$y = 3 \cdot 2 = 6$$ | the answer |
| Loss | $$(6 - 5)^2 = 1$$ | how wrong it is |
| Slope at the output | $$2 \cdot (6 - 5) = 2$$ | more output, more loss |
| Slope for $$w_1$$ | $$2 \cdot 3 \cdot 1 = 6$$ | the three links |
| Slope for $$w_2$$ | $$2 \cdot h = 2 \cdot 2 = 4$$ | a shorter chain |

With $$\eta = 0.05$$ the weights become $$1.7$$ and $$2.8$$. The new output is $$1.7 \times 2.8 = 4.76$$, and the loss falls from 1 to about 0.06.

Real networks differ in two ways. A hidden value usually feeds several neurons, so there are several ways to the loss. Multiply along each way, then **add** the results. And each neuron has its curve, which adds one more link.

<details><summary>The same example with a sigmoid in the middle</summary>

The sigmoid is $$\sigma(z) = \frac{1}{1 + e^{-z}}$$, and its slope is $$\sigma(z)(1 - \sigma(z))$$. Now $$h = \sigma(w_1 x)$$, and the chain gets that slope as an extra factor:

$$
\frac{\partial L}{\partial w_1} = 2(y - t) \cdot w_2 \cdot h(1 - h) \cdot x
$$

Take $$x = 1$$, $$w_1 = 0$$, $$w_2 = 3$$ and $$t = 1$$. Then $$h = 0.5$$ and $$y = 1.5$$. The derivative is $$2 \cdot 0.5 \cdot 3 \cdot 0.25 \cdot 1 = 0.75$$. Without such a curve, two layers are no stronger than one: $$w_2 w_1 x$$ is still a straight line.
</details>

The saving is in the reuse. The term $$2(y - t)$$ is worked out once and passed to every weight behind it. So one trip backward costs about as much as a few trips forward, even with millions of weights. This is **backpropagation**. It finds the slopes. Gradient descent then uses them to change the weights.

## How the idea came, more than once

Hinton has told the story [in an interview](https://learn.deeplearning.ai/specializations/deep-learning/lesson/yeck9/geoffrey-hinton-interview). The idea of 1982 was "mainly" Rumelhart's. Hinton then left it for the Boltzmann machine. In 1984 he tried it again, to compare the two, and it worked much better. He told this to Martin Ford for the book *Architects of Intelligence* (2018). Later he learned that others had been there before.

> "[U]sing the chain rule to get derivatives was not a novel idea."
>
> Geoffrey Hinton, Nobel Prize in Physics 2024, [interview with Andrew Ng](https://learn.deeplearning.ai/specializations/deep-learning/lesson/yeck9/geoffrey-hinton-interview)

He is right, and the list is worth knowing. Seppo Linnainmaa described the efficient backward method in his [master's thesis of 1970](https://people.idsia.ch/~juergen/linnainmaa1970thesis.pdf) in Helsinki, to study rounding errors. Paul Werbos worked on a related method in his thesis of 1974, and [applied it to neural networks in 1982](https://people.idsia.ch/~juergen/who-invented-backpropagation.html). Historians still argue about the shares. Two of these links lead to pages by Jürgen Schmidhuber, who takes part in that debate.

So what was new in 1986? The proof that it is useful. The paper in *Nature* gave a network facts about two families, for example that Colin has an aunt, Jennifer. It saw 100 of the 104 facts, and never anything about what the names mean. Inside, its hidden neurons had come to stand for things like a person's generation and branch of the family. Nobody had told it that such things exist.

[![Figure 2 of the 1986 paper: an English and an Italian family tree with the same shape](/img/writings/history/h1-family.png)](/img/writings/history/h1-family.png)

> [!PAPER] Rumelhart, Hinton and Williams (1986), Learning representations by back-propagating errors · page 1
> [![The title and abstract of the Nature paper, with the sentence about internal hidden units that come to represent important features marked](/img/writings/history/h1-backprop.png)](/img/writings/history/h1-backprop.png)
>
> **What it says:** hidden units "which are not part of the input or output come to represent important features of the task domain".
>
> **What it means:**
>
> The hidden layer invents its own words for the problem. This is the answer to the question that was open in 1969. Hinton thinks that the family example is what convinced one of the referees. The paper is honest about limits too. It says that the method may stop in a valley that is not the deepest. And in this form, it says, the method is not a plausible model of learning in brains.

## Run it: XOR falls

Two hidden neurons, nine numbers to learn, and the table that stopped the perceptron.

{{SK:h1_hidden|What a hidden layer can do for XOR. Each hidden neuron draws one line. The output neuron joins their answers with OR.}}

[![Terminal: the worked example, then a small network that learns XOR. 78 of 100 random starts succeed](/img/writings/history/h1_backprop-run.png)](/img/writings/history/h1_backprop-run.png)

Look at the two hidden columns. One neuron has learned "only the second input is on", the other "only the first". That is the plan in the drawing, but nobody gave the network this plan.

You can see the plan grow in the answers of the network.

{{SCENE:ds_h1_fold|What the small network answers at every point of the square, from the first step to the last. A flat sheet bends until two opposite corners are high. Press "Hidden 1" and "Hidden 2" to see the two simple slopes that it is made of.}}

{{FIG:h1_loss|The loss of the run in the picture. For about 100 steps almost nothing seems to happen. Then the hidden neurons find their jobs, and the loss falls fast.}}

Look at the last line as well. The start must be random, because two equal hidden neurons would get equal gradients and stay equal for ever. Our start weights are random numbers around 0, and the learning rate is 5. We count a start as a success if all four outputs are on the right side of 0.5.

Only 78 of our 100 starts got there within 5,000 steps. We did not study why the other 22 failed. The 1986 paper reports trouble of this kind in networks with "just enough connections to perform the task". A few more connections helped.

## 1989: what a network can be, and what it can read

In 1989 two groups proved how much a hidden layer can do: [George Cybenko](https://doi.org/10.1007/bf02551274), and [Kurt Hornik, Maxwell Stinchcombe and Halbert White](https://doi.org/10.1016/0893-6080(89)90020-8). This is the **universal approximation theorem**. Take any continuous function on a limited range that includes its ends, such as the numbers from 0 to 1. Take a network with one hidden layer of sigmoid neurons and a plain sum at the output.

With enough neurons, its largest error can be as small as you like. The theorem says that such a network exists. It does not say how many neurons you need, or how to find the weights.

> [!DEFINITION] Overfitting
> A model overfits when it learns the accidents of its examples and not the real pattern. It does well on the examples that it saw, and badly on new ones. A network that can fit anything can also fit noise.

### LeNet reads handwritten digits

In the same year Yann LeCun and his colleagues at Bell Labs trained a network with backpropagation. It learned to [read single handwritten digits](https://doi.org/10.1162/neco.1989.1.4.541), cut out of zip codes on real mail. It slid small detectors across the picture, and did not look at everything at once. That design is a **convolutional network**. A later version, LeNet-5, was described in 1998.

> [!PAPER] LeCun, Bottou, Bengio and Haffner (1998), Gradient-Based Learning Applied to Document Recognition · Fig. 2 · page 7
> [![Figure 2 of the LeNet-5 paper: a 32 by 32 input image of the letter A, then convolution and subsampling layers C1, S2, C3 and S4, then full connections C5, F6 and a 10-unit output](/img/writings/history/h-lenet.png)](/img/writings/history/h-lenet.png)
>
> **What it says:** each plane is a feature map, "a set of units whose weights are constrained to be identical".
>
> **What it means:**
>
> "Identical" means that one detector is used again at every place in the picture. Layers C1 and C3 find small patterns, and S2 and S4 shrink the maps. The last layers give ten outputs, one for each digit. [The story of the CNN](history-the-story-of-the-cnn.md) follows this design from a cat's brain to today.

## What came of it, and what may come next

In 2024 the two stories of the 1980s met in Stockholm. Hopfield and Hinton shared the Nobel Prize in Physics "for foundational discoveries and inventions that enable machine learning with artificial neural networks". Some researchers objected that earlier work, such as Amari's, was not honoured.

<figure><img src="/img/writings/history/h1-nobel.jpg" alt="John Hopfield and Geoffrey Hinton standing side by side on a stage" loading="lazy" /><figcaption>Geoffrey Hinton (left) and John Hopfield (right) at a press conference of the Nobel week in Stockholm, December 2024. Photo: Arthur Petron, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

Backpropagation trains almost every large model of today. The networks have grown from nine numbers to more than a trillion, but each step is still the same: forward, loss, backward, a small change.

One question from 1986 is still open. The authors wrote that their method, in that form, is not a plausible model of learning in brains. They hoped for a more natural one. Researchers still look for it, and for ways to train that need less memory and energy.

> [!NOTE] A thought
> Hinton still calls the Boltzmann machine "a much more interesting idea, even though it doesn't work as well". He tried backpropagation again to compare the two, and his favourite lost. I like that he tells this himself. It is a good habit to give your second favourite idea a fair test.

> [!TAKEAWAYS]
> - A loss says how wrong a model is. Gradient descent changes the weights in small steps to make it smaller.
> - Backpropagation multiplies the links on each way from the loss back to a weight, and adds the ways. It was found several times. The 1986 paper showed that hidden layers learn useful features.
> - A network with one hidden layer of sigmoid neurons can come close to any continuous function on a limited range. The proof does not find the weights.

## Check yourself

<details><summary>In the worked example, let x = 2 and keep w₁ = 2, w₂ = 3 and t = 5. What is the derivative for w₁?</summary>

h = 4 and y = 12. So 2(12 − 5) × 3 × 2 = 84.
</details>

<details><summary>The weight is 3, its derivative is −2 and the learning rate is 0.1. What is the new weight?</summary>

3 − 0.1 × (−2) = 3.2. A negative slope says that a slightly larger weight makes the loss smaller. A step that is too large can jump over the valley.
</details>

<details><summary>Why does backpropagation not work with the hard switch?</summary>

The switch is flat almost everywhere, so its slope is zero and gives no hint. A curve with a slope tells how much each small change helps.
</details>

These networks see one picture at a time and then forget it. A sentence needs a memory: [Teaching a Network to Remember](history-teaching-a-network-to-remember.md).

<!--PAGE
slug: history-teaching-a-network-to-remember
title: "Teaching a Network to Remember"
description: "1990 to 1997: a network that guesses the next letter and finds words, a student who finds out why networks forget, and the LSTM, a memory with gates."
-->

manyyearsagoaboyandgirl. You can read that, although nobody put in the spaces. How do you know where a word ends? In about 1990 Jeffrey Elman, a language scientist in San Diego, [gave lines like this one](https://langev.com/pdf/elman90findingStructure.pdf) to a small neural network. It had one job: guess the next letter.

> "Time is clearly important in cognition."
>
> Jeffrey Elman, [Finding Structure in Time](https://langev.com/pdf/elman90findingStructure.pdf), 1990

[Backpropagation had just made hidden layers useful](history-neural-networks-learn-again.md). But the examples there were one fixed input at a time. Speech and text arrive piece by piece. The authors of 1986 had already drawn a network with a loop, and now people began to use the idea. This page is about memory: how networks got it, why they lost it again, and how a gate saved it.

> [!TIP] The whole page in one minute
> A recurrent network carries a summary from step to step. To learn, the gradient must travel back through the steps, and it often shrinks on the way. After a few dozen steps, almost nothing may be left. The LSTM of 1997 adds a track where memory and gradient can travel almost unchanged. Gates decide what goes on it.

## 1990: a network that reads

Elman's first choice was not obvious. You could show a network the whole sentence at once, with one place for each word. But then a sentence that is one word longer does not fit, and the same word at another place looks like something new. Elman built on an idea of Michael Jordan from 1986. Give the network its own last state as an extra input.

> [!DEFINITION] Recurrent neural network (RNN)
> A network that reads a sequence one step at a time. At each step it mixes the new input with its own **hidden state** from the step before. The result is the new hidden state.

It is like reading a book with one small index card for your notes. After each word, you write a new card from the old card and the new word.

{{SK:h1_card|The card is the only thing that goes from step to step. Everything that the network wants to remember must fit on it. In a real network the card holds numbers, and no words.}}

$$
h_t = \tanh\big( W_h \, h_{t-1} + W_x \, x_t + b \big)
$$

$$x_t$$ is the input at step $$t$$, and $$h_{t-1}$$ is the old card. $$W_h$$ and $$W_x$$ are tables of weights that the network learns, and $$b$$ is a bias. The function $$\tanh$$ squeezes every number into the range from $$-1$$ to $$1$$. The result $$h_t$$ is the new card. The same weights are used at every step, so the sentence can have any length.

Take a card with one number, and let $$W_h = 0.5$$, $$W_x = 1$$ and $$b = 0$$. The old card says $$0.8$$ and the new input is $$0.6$$. Then $$h_t = \tanh(0.5 \times 0.8 + 1 \times 0.6) = \tanh(1.0) \approx 0.76$$.

This is the form that people use now. Elman's network had a sigmoid in place of $$\tanh$$. A second table of weights turned the card into a guess for the next letter. Each letter was written as five numbers, each 0 or 1. The loss was the squared difference between the guessed numbers and the real ones.

### It finds the words

Elman's text used only 15 different words. It had 1,270 words in all, which he cut into 4,963 letters without any spaces. His network had only 20 hidden units. It never became good at guessing. But look at where it was wrong.

At the first letter of a word, the error was usually high. Many letters could come next. Further inside the word, it tended to fall: after "yea", an "r" is likely. So the error gave a good hint where words begin, although nobody had told the network that words exist. It was only a hint. After "the", the network could not know if a "y" would follow.

In another test he gave it whole words from simple sentences. Inside the network, nouns gathered with nouns and verbs with verbs. To guess the next thing, it had found a piece of grammar.

Remember this experiment. Guess the next piece, and learn the structure of language on the way. The large language models of today also learn by guessing the next piece. They use a different loss, which asks how much chance they gave to the right piece. Elman himself warned that his test was not a model of how children learn words.

## 1991: why networks forget

### The long way back

Now take a harder case. "The river was wide, and after a long walk in the heat we sat down on the bank." To know which bank is meant, you need "river", many words earlier.

To learn that link, the error at "bank" must send its gradient back to "river", one step at a time. This is **backpropagation through time**. At each step the gradient is multiplied by a number. This is the chain rule again, the row of gears from the last page. But now the row has one gear for each word.

> [!DEFINITION] Vanishing gradient
> The gradient is the signal that tells each weight how to change. It vanishes when it becomes smaller at each step on its way back, so that the early steps learn almost nothing. The network can still read the early words. It only gets no advice on how to keep them.

For one path back through $$k$$ steps, with the same factor $$a$$ at each step, the signal is multiplied by:

$$
\underbrace{a \times a \times \cdots \times a}_{k \text{ times}} = a^{k}
$$

Let $$a = 0.5$$. After 10 steps, $$0.5^{10}$$ is about 0.001. After 20 steps it is about 0.000001, one part in a million. With $$a = 1.1$$ the opposite happens: after 100 steps the signal is about 13,781 times larger. It **explodes**.

Only a factor very near 1 survives a long trip. What counts is its size without the sign: $$-2$$ explodes too.

Send a correction back through our sentence and try four factors.

{{SCENE:ds_h1_signal|A correction travels from "bank" back to "river", 16 words earlier. Its width is its strength. With a factor of 0.5 it is gone after a few words. Try 1.1, where it grows, and 1, where it arrives unchanged.}}

<details><summary>The same step in a real network</summary>

A real card holds many numbers, so the factor is a table of weights. Let $$g_t$$ be the gradient for the card at step $$t$$. One step back, for the error that comes from later steps:

$$
g_{t-1} = W_h^{\top} \big[ (1 - h_t^2) \odot g_t \big]
$$

The sign $$\top$$ turns the table on its side, and $$\odot$$ multiplies place by place. The part $$1 - h_t^2$$ is the slope of $$\tanh$$. In our example with one number, the factor is $$0.5 \times (1 - 0.76^2) \approx 0.21$$. The factor changes at each step, and what counts is the whole product. The same weights are used at each step, so their gradients from all steps are added.
</details>

Where does the factor come from? It is the slope of the squeezing curve times a weight. For the sigmoid curve, the slope is never more than 0.25. So with one path and a weight between $$-4$$ and 4, the factor is always smaller than 1, and the signal must fade. For $$\tanh$$ the slope is at most 1, so there the limit for the weight is 1.

### A student's thesis

Sepp Hochreiter worked this out in 1991, in his [diploma thesis](https://people.idsia.ch/~juergen/SeppHochreiter1991ThesisAdvisorSchmidhuber.pdf) at the Technical University of Munich. His adviser was Jürgen Schmidhuber. The thesis was in German, and it did not become widely known at first. In 1994 Yoshua Bengio, Patrice Simard and Paolo Frasconi published [their own analysis](https://doi.org/10.1109/72.279181) in English. Its title says it all: "Learning long-term dependencies with gradient descent is difficult".

<figure class="narrow"><img src="/img/writings/history/h1-hochreiter.jpg" alt="Sepp Hochreiter in front of a book shelf" loading="lazy" /><figcaption>Sepp Hochreiter at his institute. Photo: Eulenreich, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

I did not find a first-hand account of the moment when Hochreiter had the idea. But the papers show the path. First he found the exact reason for the failure. That leads to a clear question: can one path carry the signal back without making it smaller?

## 1997: a factor of exactly 1

If every factor below 1 fades and every factor above 1 explodes, then use 1. This is the heart of the **Long Short-Term Memory**, or LSTM, which Hochreiter and Schmidhuber published in 1997. They gave the network a cell that hands its value to itself with weight 1.0. They named this loop the "constant error carousel".

> [!PAPER] Hochreiter and Schmidhuber (1997), Long Short-Term Memory · Figure 1 · page 7 of the authors' copy
> [![Figure 1 of the LSTM paper: a memory cell with an input gate and an output gate around a central unit with a self-connection of weight 1.0](/img/writings/history/h-lstm.png)](/img/writings/history/h-lstm.png)
>
> **What it says:** the loop with weight 1.0 "builds the basis of the 'constant error carrousel' CEC". The gate units "open and close access to CEC".
>
> **What it means:**
>
> The loop marked 1.0 is the heart of it. What is inside stays, and the gradient that travels back through it keeps its size. But a memory that never changes is useless, and one that changes at every word is no memory. So the authors put a gate before it and a gate after it. The network learns when to open them.

### The belt and its gates

Think of a conveyor belt that runs through time. Things lie on it and travel along. Workers at the side may put something on, take something off, or look.

{{SK:h1_belt|The LSTM as it is used today. The cell of 1997 had the input gate and the output gate. The forget gate came in 1999.}}

With only two gates, the belt could fill up and never be cleared. In 1999 Felix Gers, Schmidhuber and Fred Cummins added the third one, the forget gate. [Their full paper](https://doi.org/10.1162/089976600300015015) came out in 2000.

> [!DEFINITION] Gate
> A number between 0 (shut) and 1 (open) for each place in the memory. The network computes it from the new input and its last output, with weights that it learns. Something is multiplied by the gate: with 0 nothing passes, with 1 all of it passes. A real gate is usually somewhere in between.

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)
$$

$$c_t$$ is the memory, the belt, at step $$t$$. $$f_t$$, $$i_t$$ and $$o_t$$ are the forget gate, the input gate and the output gate. $$\tilde{c}_t$$ is the new content that wants to get on. The sign $$\odot$$ says: multiply place by place. So the new memory is the old memory, partly kept, plus the new content, partly written. The output $$h_t$$ is what the network shows of it.

<details><summary>How the gates and the new content are computed</summary>

Each gate looks at the new input $$x_t$$ and the last output $$h_{t-1}$$:

$$
f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f), \qquad \tilde{c}_t = \tanh(W_c x_t + U_c h_{t-1} + b_c)
$$

The gates $$i_t$$ and $$o_t$$ have the same form as $$f_t$$, each with its own weights $$W$$ and $$U$$ and its own bias $$b$$. The sigmoid $$\sigma$$ gives a number between 0 and 1, which is right for a gate. The $$\tanh$$ gives new content between $$-1$$ and 1. For example, if the sum inside is 2, then $$f_t = \sigma(2) \approx 0.88$$, so 88% is kept.
</details>

Take one place that holds $$0.8$$. With $$f_t = 1$$ and $$i_t = 0$$, the new value is $$1 \times 0.8 + 0 \times \tilde{c}_t = 0.8$$. The memory passes unchanged, and so does the gradient on this path. Now let $$f_t = 0.5$$, $$i_t = 1$$ and $$\tilde{c}_t = 0.3$$. The new value is $$0.5 \times 0.8 + 1 \times 0.3 = 0.7$$. Half of the old is gone, and the new is written in.

Look at the plus sign. A plain RNN rewrites the whole card at every step. The LSTM adds to what is there. On the direct path along the belt, the factor for the gradient is just $$f_t$$. So the signal can still fade: with a gate of 0.99, only 37% is left after 100 steps.

### How far does it reach?

The paper tested this with a hard game. The network sees one important symbol, then a long row of random ones. At the end it must say what the important symbol was.

> [!PAPER] Hochreiter and Schmidhuber (1997), Long Short-Term Memory · Table 3 · page 1756
> [![Table 3 of the LSTM paper: time lags from 50 to 1000 and the number of training sequences until success, from 30,000 to 203,000, with the first line for a lag of 1000 marked](/img/writings/history/h1-lstm-table.png)](/img/writings/history/h1-lstm-table.png)
>
> **What it says:** with 1,000 random symbols in between, LSTM succeeds after 49,000 training sequences. The other methods "have no chance of solving this task".
>
> **What it means:**
>
> The distance grew 20 times, from 50 to 1,000. The number of examples grew only from 30,000 to 49,000. But each example is longer, and the network also grew, from 364 weights to 6,064. With the small network, 1,000 steps needed 203,000 examples. The lower lines are harder, because fewer different random symbols come up again and again. These are games made for the test, and not real language.

{{FIG:h1_lag|The first five lines of the same table. Each bar is a mean of 20 trials. In these runs, the number of different random symbols grew with the distance.}}

### Run it: the signal and the game

We built both networks with 16 hidden units. We measured the score in a simpler form of the game, and the signal that reaches the early steps.

[![Terminal: scores of a plain network and an LSTM at four distances, and the size of the error signal](/img/writings/history/h1_vanish-run.png)](/img/writings/history/h1_vanish-run.png)

Start with the lower half, the signal before any training. After 50 steps back, less than one part in ten trillion is left in the plain network. In the memory of the LSTM, about 9% is left. We measured the length of the gradient for the card, or for the belt, and compared it with its length one step from the end.

The game is less tidy. At 50 steps the plain network learned in most runs and scored 90% on average, and the LSTM scored 100%. At 100 steps both had trouble. The plain network reached 66% on average: two runs were perfect, and one gave the wrong answer every time. Our LSTM got 50%, no better than a coin.

So a better path for the signal helps, but it is no promise of success. We did not find out why our LSTM failed at 100 steps. The authors of 1997 reached 1,000 steps with another design, another recipe and a somewhat different game.

{{FIG:h1_signal|The signal in our two untrained networks, on a scale where each line is a fixed number of times smaller than the one above. The plain network loses it. The LSTM keeps much more. Each value is compared with the signal one step back. Geometric mean of 20 networks.}}

This is a small test with a modern recipe, and not a copy of the 1997 experiment. It has a forget gate, which starts mostly open. That is a later habit. A longer training or another recipe would move these numbers.

## What came of it, and what may come next

Here is the whole road from 1943 to 1997. Each answer opened the next question.

| Idea | What it made possible | What was still missing |
|---|---|---|
| Artificial neuron, 1943 | compute a rule | a person sets it |
| Perceptron, 1958 | learn from mistakes | one line cannot solve XOR |
| Backpropagation, 1986 | train hidden layers | the signal fades in long sequences |
| LSTM, 1997 | keep a memory for a long time | one step after another |

The LSTM was ahead of its time. It needed more data and faster computers than most people had in 1997. Both came. In 2016 [Google's new translation system](https://arxiv.org/abs/1609.08144) used a deep LSTM network, with 8 layers to read and 8 to write.

One limit stayed. The card for word 100 needs the card for word 99, and that one needs the card for word 98. So you cannot read all the words at the same time, even with a thousand processors. In 2017 a new design gave up the card and let words look at each other directly. (A network that writes may use only the words up to the present place.) [The page on the Transformer](history-the-transformer.md) tells that story.

But the old idea is not dead. In a Transformer of the usual kind, each new word costs more work as the text gets longer. A network with a card does the same work for each new word. So people look for a mixture.

In 2024 a group around Hochreiter presented [xLSTM](https://arxiv.org/abs/2405.04517), which changes the gates and the memory so that parts of it can be trained in parallel. Nobody knows yet which form of memory will win for very long texts. Perhaps both will stay.

> [!NOTE] A thought
> The best part of this story for me is the order. Hochreiter did not try twenty tricks. He first asked why the thing fails, and found one number that must be 1. If you are stuck, it may be cheaper to understand the failure than to try the next fix.

> [!TAKEAWAYS]
> - A recurrent network carries a hidden state from step to step, with the same weights each time.
> - Elman (1990) let one guess the next letter, and its errors gave a hint where words begin.
> - The gradient that travels back is multiplied at each step. With factors below 1 in size it vanishes, above 1 it can explode.
> - The LSTM (1997) gives the memory a loop with weight 1 and adds gates. The forget gate came in 1999.
> - It still reads one step after another, and that limit opened the door for the Transformer.

## Check yourself

<details><summary>The factor per step is 0.9. Is the signal still useful after 100 steps?</summary>

0.9 to the power 100 is about 0.00003. Almost nothing is left, although 0.9 looks close to 1.
</details>

<details><summary>A memory place holds 2. The forget gate is 0.25, the input gate is 0.5 and the new content is 0.4. What is the new value?</summary>

0.25 × 2 + 0.5 × 0.4 = 0.5 + 0.2 = 0.7.
</details>

<details><summary>The memory holds 0.8. The forget gate is 1, the input gate is 0 and the output gate is 0. Is the memory lost?</summary>

No. The memory still holds 0.8, and only the output is 0. A closed output gate hides the memory and does not erase it.
</details>

<details><summary>Why did Elman's network make larger errors at the start of a word?</summary>

After a complete word, many different letters can follow. Inside a word, the letters so far often leave few choices.
</details>

<details><summary>What can a thousand processors not speed up in an LSTM?</summary>

The walk through the sequence. Each step needs the result of the step before.
</details>

The ideas were ready by 1997. The data and the machines were not. What happened in between is the story of [the quiet years and deep learning](history-the-quiet-years-and-deep-learning.md).
