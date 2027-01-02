---
title: "Cats, Maps and Matchboxes: Learning by Trial and Error"
description: "How a hungry cat in a box, a mathematician who had to hide his mathematics and a machine made of matchboxes gave us the ideas of reinforcement learning, from 1898 to 1961."
date: 2026-10-22
tags: [history, reinforcement-learning, deep-learning]
series: "How AI Got Here"
series_part: 3
motif: waves
accent: "#7cb7ff"
---

In the 1890s the psychologist Edward Thorndike was unhappy with the books about clever animals. They were full of stories from proud owners. He wrote:

> "They have all been about animal intelligence, never about animal stupidity."
>
> Edward Thorndike, [Animal Intelligence](https://psychclassics.yorku.ca/Thorndike/Animal/chap2.htm), 1898

He wanted experiments in place of stories. So he built wooden boxes, put a hungry cat in one, laid food outside, and took the time. How does an animal find the right action when nobody shows it?

Sixty years later, people asked the same question about machines. This page tells how trial and error became mathematics, and then a machine. It is the start of **reinforcement learning**. The [earlier methods](classical-machine-learning.md) all had examples with the right answers. Here there are none, only "better" or "worse".

A chat model meets the same problem today. It writes an answer one word at a time, and a score may come only at the end. Which of its many choices should it repeat?

> [!TIP] The whole idea in one minute
> An **agent** acts, the world answers with a new situation and a **reward**, and the agent wants the largest total reward over time. Thorndike saw this in cats. In the 1950s Richard Bellman wrote it as one equation: a good choice now must count the best choices later. Around 1960, machines began to do it.

{{FIG:old5_1|The ideas are old and the big results are recent. This page covers the first four rows.}}

## 1898 to 1911: cats in boxes

### What Thorndike saw

A loop of string, a lever or a latch opened the door. At first a cat scratched and pushed at everything. By chance it clawed the loop, the door fell open, and it ate. Then it went back into the box.

<figure class="narrow"><img src="/img/writings/history/img-puzzlebox.png" alt="A line drawing of a wooden cage with vertical bars, a door, and strings and a latch at the top" loading="lazy" /><figcaption>One of Thorndike's puzzle boxes, Figure 1 of his 1898 monograph on animal intelligence. Public domain, via Wikimedia Commons.</figcaption></figure>

Over many trials the time fell, slowly and unevenly. Thorndike looked for a sudden drop, the sign of an animal that sees through the problem. He did not find one, except where the way out was very simple. The action that led to food had become more likely, and that was all. In 1911 he gave the rule a name:

> [!DEFINITION] Law of effect
> Thorndike's rule from animal learning. An action followed by a good result becomes more likely in the same situation, and one followed by a bad result becomes less likely.

### The words of the field

Today this has a small set of words. Think of a video game. You are the **agent**, and the game is the **environment**. The situation of the game now is the **state**. The button you press is the **action**. The points you get are the **reward**.

> [!DEFINITION] Agent and environment
> The **agent** is the learner that chooses actions. The **environment** is everything outside it: a game, a robot's body and room, a market. The agent cannot change the environment's rules; it only chooses actions.

> [!DEFINITION] State, action and reward
> A **state** $$s$$ is the situation the agent is in. An **action** $$a$$ is one of the choices it can make there. A **reward** $$r$$ is a number the environment returns after each action: positive is good, negative is bad. Often the agent sees only part of the state, an **observation**. One picture of a ball does not show which way it flies.

> [!DEFINITION] Policy
> The agent's way of choosing actions, written $$\pi(a \mid s)$$: the probability of taking action $$a$$ in state $$s$$. Learning in this field means finding a better policy.

{{FIG:old5_2|Every method of reinforcement learning fits this loop. Only the way the agent learns from the rewards changes.}}

One thing makes the loop hard. The agent never sees the right action, only rewards, and a reward may arrive long after the action that caused it. A chess game is won or lost at move 60, but the mistake may have been move 12. Finding which earlier action deserves the credit is the **credit assignment problem**.

### Reward now, reward later

A reward now is worth more than the same reward later, partly because later is less certain. So the agent adds up future rewards, but shrinks each one by a factor for every step of waiting. The first reward comes at once and does not shrink. The total is called the **return**.

$$
G_t = r_{t+1} + \gamma\, r_{t+2} + \gamma^2\, r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k\, r_{t+k+1}
$$

$$G_t$$ is the return from time step $$t$$. $$r_{t+1}$$ is the reward that arrives after the action at time $$t$$, $$r_{t+2}$$ the one after that, and so on. The **discount factor** $$\gamma$$ (gamma) is a number between 0 and 1. Each step of waiting multiplies a reward by one more $$\gamma$$.

> [!DEFINITION] Discount factor
> A number $$\gamma$$ between 0 and 1 that sets how much the agent cares about later rewards. With $$\gamma$$ near 0 it is short-sighted; with $$\gamma$$ near 1 it plans far ahead.

Take $$\gamma = 0.9$$ and three steps with rewards 0, 0 and 1. The return is $$0 + 0.9 \times 0 + 0.81 \times 1 = 0.81$$: the prize at the third step counts as 0.81 now. If the agent got a reward of 1 at every step forever, the return would be $$1 / (1 - 0.9) = 10$$. With $$\gamma$$ below 1 and rewards of limited size, even an endless sum stays finite.

## 1950: a name that nobody could object to

In the autumn of 1950, the mathematician Richard Bellman worked at the RAND Corporation, which the US Air Force paid. He studied problems with many decisions, one after the other. First he needed a name. In his autobiography he tells that the Secretary of Defense, Charles Wilson, hated the word "research". So Bellman looked for a word to hide the mathematics. He chose **dynamic programming**:

> "It was something not even a Congressman could object to. So I used it as an umbrella for my activities"
>
> Richard Bellman, Eye of the Hurricane, 1984, quoted by [Stuart Dreyfus](https://doi.org/10.1287/opre.50.1.48.17791), 2002

It is a good story, and it cannot be quite exact. Bellman [printed the name in 1952](https://doi.org/10.1073/pnas.38.8.716), and Wilson came into office only in 1953.

### The idea: solve it from the end

If the best route from Delhi to Mumbai passes through Jaipur, then its last part must be the best route from Jaipur to Mumbai. If it were not, you could improve the whole route. Bellman called this the **principle of optimality**. So you can solve a long problem backwards, one stage at a time, and use each answer again.

{{SK:h5_signs|Start at the goal and work back. Each town needs only the signs of its neighbours, not the whole map.}}

The signs count the time that is left, so a small number is good. Below we count reward, so a large number is good. The way of working backwards is the same.

> [!DEFINITION] Markov decision process (MDP)
> The loop as mathematics, from Bellman's paper of 1957. It has a set of states, a set of actions and the probability $$P(s' \mid s, a)$$ of reaching $$s'$$ after action $$a$$ in state $$s$$. It also has a reward for each step and a discount factor. "Markov" means that the next state and the reward depend only on the current state and action, not on the earlier history.

### The value of a state

The number on each sign is the **value** of a state: how good is it to be here?

> [!DEFINITION] Value function
> $$V^{\pi}(s)$$ is the expected return if the agent starts in state $$s$$ and then follows the policy $$\pi$$. A high value means "this is a good place to be, if I keep acting this way".

Our running example is a corridor of five cells. Cell 0 is a pit with a reward of $$-1$$ and cell 4 is a goal with a reward of $$+1$$. Reaching either one ends the episode. The agent starts in cell 2 and can step left or right. Every other step gives a reward of 0, and $$\gamma = 0.9$$.

{{FIG:old5_3|The same cells have different values under different policies. A value is "how good it is to be here, if I keep acting this way". Numbers from our script.}}

The **Bellman equation** links a state to its neighbours. The value of a state is the reward of the next step plus the discounted value of where you land, averaged over what can happen.

$$
V^{\pi}(s) = \sum_{a} \pi(a \mid s) \sum_{s'} P(s' \mid s, a)\, \big[\, r + \gamma\, V^{\pi}(s') \,\big]
$$

Read it from the outside in. The first sum runs over the actions $$a$$, each weighted by how often the policy picks it, $$\pi(a \mid s)$$. The second sum runs over the next states $$s'$$, each weighted by its probability $$P(s' \mid s, a)$$. Inside the brackets, $$r$$ is the reward of that step and $$\gamma\, V^{\pi}(s')$$ is the discounted value of the next state. If chance decides the reward, $$r$$ is its average for that action and that next state.

Check it on cell 3 under a random policy that picks left or right half the time. Going right reaches the goal: reward 1, and the episode ends, so the next value is 0. Going left reaches cell 2, with reward 0, and $$V(2) = 0$$: from the middle, the pit and the goal are equally likely, and they cancel. So $$V(3) = 0.5 \times (1 + 0) + 0.5 \times (0 + 0.9 \times 0) = 0.5$$. Our script solves all three cells: $$-0.5$$, 0 and 0.5.

### The best policy

The random policy is not very good. For the best policy, take the best action in place of the average:

$$
V^{*}(s) = \max_{a} \sum_{s'} P(s' \mid s, a)\, \big[\, r + \gamma\, V^{*}(s') \,\big]
$$

$$V^{*}$$ is the **optimal value function**: the value of each state when the agent acts as well as possible from then on. The $$\max_a$$ picks the action whose one-step look-ahead is largest. Once you know $$V^{*}$$, the best policy is easy: in each state, take the action that achieves the max.

{{FIG:old5_4|A backup looks one step ahead, adds the reward to the discounted value of the next cell, and keeps the best. Value iteration does this for every cell, again and again.}}

**Value iteration** solves the equation by starting from all zeros and applying it to every state again and again. On the corridor, the first sweep sets $$V(3) = 1$$, because the goal is one step away. The second sweep sets $$V(2) = 0.9$$, and the third sets $$V(1) = 0.81$$. After that, nothing changes. The good news spread backwards from the goal, one cell per sweep.

Watch the sweeps on the corridor.

{{SCENE:ds_h5_corridor|The corridor with a pit and a goal. The height of a pillar is the value of its cell. With random steps the middle stays at 0. Press "Best steps" and watch the good news walk back from the goal, one cell in each sweep.}}

There is a catch, and Bellman named it himself: the **curse of dimensionality**. The method needs a full table of states, and the number of states explodes. Backgammon has about $$10^{20}$$ positions. And in most real problems nobody gives you the probabilities $$P$$. You have to find out by trying, as the cat did.

## 1948 to 1961: machines that try

Alan Turing wrote a report in 1948 with a plan for a "pleasure-pain system". The machine makes random choices. Pleasure keeps them, and pain deletes them. He reported [some first experiments](https://awards.acm.org/about/2024-turing), and little more came of it. Then, in the 1950s, real machines appeared.

<figure><img src="/img/writings/history/img-h5-theseus.jpg" alt="A metal maze with low walls behind glass, and a small mouse on wheels in it" loading="lazy" /><figcaption>Claude Shannon's maze for the mechanical mouse Theseus, 1952. The mouse tried directions until one worked, and relays below the floor remembered it. MIT Museum. Photo: Daderot, CC0, via Wikimedia Commons.</figcaption></figure>

### 1959: Samuel's checkers player

Arthur Samuel at IBM used his spare time to teach a computer checkers. The machine was an IBM 701, and later its successors. His paper of 1959 has the words "machine learning" in its title, and it opens with a strong claim:

> "a computer can be programmed so that it will learn to play a better game of checkers than can be played by the person who wrote the program."
>
> Arthur Samuel, [Some Studies in Machine Learning Using the Game of Checkers](https://doi.org/10.1147/rd.33.0210), 1959

<figure class="narrow"><img src="/img/writings/history/img-ibm701.jpg" alt="The front panel of an IBM 701 computer, with rows of lights for its registers and banks of switches" loading="lazy" /><figcaption>The operator's console of an IBM 701, on display at the Computer History Museum. Photo: Dan, CC BY 2.0, via Wikimedia Commons.</figcaption></figure>

The program gave each board a score, a weighted sum of signs such as the number of pieces. It looked a few moves ahead. Then it changed its weights, so that today's score came closer to the score that it saw further on. It learned from its own later judgement. That idea returns on the next page.

### 1961: a machine made of matchboxes

Donald Michie in Britain had no computer for his idea, so he [built it from matchboxes](https://people.csail.mit.edu/brooks/idocs/matchbox.pdf). **MENACE** learned noughts and crosses (tic-tac-toe). Each box stood for one position on the board. Turned and mirrored boards shared a box. Inside were coloured beads, one colour for each possible move.

<figure><img src="/img/writings/history/img-menace.jpg" alt="Rows of small white, blue and pink matchboxes stacked on a table, a modern rebuild of the MENACE machine" loading="lazy" /><figcaption>A modern rebuild of MENACE by Matthew Scroggs. Each matchbox stands for one board position. Photo: Matthew Scroggs, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

To move, you take the box for the board, shake it, and the first bead that rolls to the front is the move. After a win, each box that was used gets three more beads of its colour. After a draw it gets one more. After a loss the bead is taken away.

{{SK:h5_beads|One matchbox is a policy for one state. Three more blue beads make the blue move more likely next time.}}

You can do one lesson in Python. Guess the second number before you run it:

```python
blue, total = 4, 12
print(round(blue / total, 2))   # 0.33, the chance of blue before the game
blue, total = blue + 3, total + 3
print(round(blue / total, 2))   # 0.47, after a win with blue
```

Now change one line, so that blue loses instead. The chance must fall to 0.27.

We rebuilt it in software. Michie wrote of 287 boxes; [later counts](https://rodneybrooks.com/forai-machine-learning-explained/) and ours give 304.

[![Terminal: 200 MENACE machines win more often against a random player and lose less often against a perfect player](/img/writings/history/h5_menace-run.png)](/img/writings/history/h5_menace-run.png)

{{FIG:h5_menace|Each point is a group of 25 games. The machines get better from matchboxes alone. Against a perfect player nobody can win, so a draw is the best result.}}

It learns: against the perfect player, its losses fall from 72.1% in the first 10 games to 56.3% in the last 100. But look at the last line of the second test. 110 of 200 machines had no beads left in their very first box. Every game uses that box, and each loss takes a bead out of it. With no bead to draw, the machine cannot make its first move, and the game counts as lost.

Our opponents are simple ones. Michie played the games himself. He reported a much faster gain, in only 220 games.

## 1933 to 2002: explore or exploit?

The empty boxes show a question that is older than computers. You have a favourite restaurant. Tonight you can go there again, or try a new place that may be better or worse. If you never try, you never find the better one. If you always try, you waste most evenings.

> [!DEFINITION] Exploration and exploitation
> **Exploitation** means choosing the action that looks best so far. **Exploration** means trying other actions to learn more about them. An agent that only exploits can get stuck on a poor choice it happened to like early.

The cleanest version of the problem is a row of slot machines, each with an unknown chance of paying out. This is the **multi-armed bandit**, named after the "one-armed bandit" slot machine. William Thompson wrote about [a version of it](https://doi.org/10.1093/biomet/25.3-4.285) in 1933, and Herbert Robbins [framed the modern problem](https://doi.org/10.1090/S0002-9904-1952-09620-8) in 1952. There is only one state, so the whole difficulty is exploration.

The simplest answer is **ε-greedy** (epsilon-greedy). Most of the time, pull the arm with the best average so far. With a small probability $$\varepsilon$$, pull a random arm instead. We tested it with two machines.

{{FIG:old5_5|Arm A pays 1 with probability 0.4 and arm B with probability 0.6. Pure greed often locks onto the worse arm (it ends on arm B in only 57.9% of runs). A little exploration finds B every time. Numbers from our script.}}

Pure greed earned 0.5155 per pull. With $$\varepsilon = 0.1$$, the agent earned 0.5815, and at the end of every one of the 2,000 runs it knew that B is better. The best possible is 0.6. A little curiosity paid for itself.

A smarter rule explores where it knows least. Peter Auer, Nicolò Cesa-Bianchi and Paul Fischer analysed the [**upper confidence bound** rule](https://doi.org/10.1023/A:1013689704352) in 2002. It adds a bonus to each arm that shrinks as the arm is tried more often.

$$
a_t = \arg\max_{a} \left[\, Q(a) + c \sqrt{\frac{\ln t}{N(a)}} \,\right]
$$

$$Q(a)$$ is the average reward of arm $$a$$ so far, and $$N(a)$$ is how many times it has been pulled. $$t$$ is the total number of pulls. $$\ln$$ is the natural logarithm and $$c$$ sets the size of the bonus (theirs was $$\sqrt{2}$$). "$$\arg\max_a$$" means "the arm that makes the bracket largest".

First, pull each arm once, so that $$N(a)$$ is never 0. Now take $$t = 100$$ and $$c = 1$$. Arm A has an average of 0.60 from 90 pulls and scores $$0.60 + 0.2262 = 0.8262$$. Arm B has an average of 0.40 from only 10 pulls and scores $$0.40 + 0.6786 = 1.0786$$. So the rule tries B again, because it knows too little about it.

## What came of it, and what may come next

Everything is here already: trial and error, a value for each state, learning from later judgement, and curiosity. What was missing was a way to join them, without a full map and without a box for each state.

Two old problems are still open. Which of many actions earned the reward? And how much should a machine explore, when a wrong try costs money or hurts somebody? A cat in a box can scratch at everything. A robot near people cannot.

> [!NOTE] A thought
> MENACE is the best first machine we know for a class. You can open a box, count the beads and see what it has learned. We also like its empty box. When people speak of "rewards" and "punishments" for a model today, it is a good picture to keep in mind.

> [!TAKEAWAYS]
> - Reinforcement learning is Thorndike's law of effect made precise: actions that bring more reward than others become more likely.
> - Bellman's equation says that the value of a state is the reward now plus the discounted value of what follows. If the task has an end, you can solve it from there.
> - Samuel's checkers player learned from its own later judgement, and MENACE learned with beads in matchboxes.
> - An agent that only repeats its best choice so far can stay on a bad one forever. It must explore.

## Check yourself

<details><summary>With γ = 0.9, what is a reward of 1 worth now, if it comes at the third step?</summary>

It is multiplied by 0.9 twice: $$0.9 \times 0.9 \times 1 = 0.81$$.

</details>

<details><summary>Why can you solve the corridor backwards from the goal?</summary>

Because the value of a cell depends only on the next reward and the value of the next cell. Once the cell beside the goal is known, the one before it can be computed, and so on.

</details>

<details><summary>Why did some matchbox machines stop playing?</summary>

Each loss takes a bead out of every box that was used. The first box is used in every game. A machine that loses often at the start empties it, and then it has no move.

</details>

<details><summary>Arm A was pulled 90 times, arm B 10 times, and A has the better average. Why may the rule still choose B?</summary>

The bonus is larger for an arm that was tried less often. We know little about B, so its true value may be higher than its average.

</details>

Next: in 1979 two people in Massachusetts looked at these old ideas again. [Learning From Surprise](history-learning-from-surprise.md) tells how a pole on a cart, a weather forecast and a game of backgammon brought them together.

<!--PAGE
slug: history-learning-from-surprise
title: "Learning From Surprise: Critics, Q-Values and Backgammon"
description: "How a pole on a cart, a weather forecast and the question of how animals learn gave us actor-critic, TD learning, Q-learning, TD-Gammon and the policy gradient, from 1979 to 2000."
-->

In the late 1970s, Harry Klopf of the US Air Force had an unusual idea about the brain. Most theories said that a brain tries to stay in balance. Klopf thought that it wants *more*: each nerve cell looks for pleasure and avoids pain. He helped to find money to test it at the University of Massachusetts. There he brought two people together: Andrew Barto and a student, Richard Sutton.

They were asked to check if the idea was any good. By the end of 1979 they had found something simpler below it, and hardly anyone was working on it:

> "This was simply the idea of a learning system that wants something, that adapts its behavior in order to maximize a special signal from its environment."
>
> Richard Sutton and Andrew Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), preface, Turing Award 2024

[Trial and error](reinforcement-learning-history.md) was old. They saw that it had never been worked out. This page tells what came of it in twenty years.

> [!TIP] The whole idea in one minute
> Do not wait for the end to learn. Compare what you expected a moment ago with what you expect now. The difference is a **surprise**, and it is enough to learn from. **TD learning** learns the value of a state this way, and **Q-learning** the value of an action. An **actor-critic** uses the surprise to train a second part that chooses. **Policy gradients** change the choices directly.

## 1983: an actor and a critic

Hold a broom upright on your hand. You must move all the time, and when it falls, it is too late to ask which move was the wrong one. In 1983 Barto, Sutton and Charles Anderson gave [this problem](https://doi.org/10.1109/TSMC.1983.6313077) to a program. It had a pole on a cart. Fifty times a second it chose a push to the left or to the right. 

The only reward was $$-1$$ when the pole fell or the cart ran off the track. Michie and Roger Chambers had used the same task in 1968.

Their program had two parts. The **actor** chooses the push. The **critic** learns to say how good the present moment is. When its opinion drops and no reward makes up for it, the last push was probably bad, even if the pole still stands. So the critic turns one rare signal into a small judgement at every step.

{{FIG:old5_7|The critic's message to the actor is the surprise: better or worse than expected.}}

We rebuilt it with the constants of the paper. It sees only in which of 162 boxes the situation lies, for example "pole slightly left, moving right". We ran it with the critic and without:

[![Terminal: at try 100 the pole stands for half a second without the critic, and for many minutes with it](/img/writings/history/h5_pole-run.png)](/img/writings/history/h5_pole-run.png)

On the next chart, each line going up means ten times as long. So seconds and hours fit on one picture.

{{FIG:h5_pole|How long the pole stands, the middle one of 20 runs. A run ends after 100 tries or 2.8 hours in all. If the pole still stands then, we use that time for the tries that are left. So the last orange points are partly estimates.}}

At the first try, both drop the pole after 0.4 seconds. Without the critic, try 100 is hardly better: 0.5 seconds. With it, the middle value is 29 minutes.

That value is partly an estimate. In 11 of the 20 runs, the program had not used up its 100 tries when the 2.8 hours were over. For those we carried the time of the last try forward. The authors report the same picture. Note what we did not test: a real cart, noise, or other tasks.

## 1988: learn from the next guess

### The idea

Sutton explains it with a weather forecast. Each day of the week you say how likely rain is on Saturday. On Monday you say 50%, on Tuesday 75%.

Must you wait for Saturday to learn? No. If Tuesday's guess is better informed, Monday's was too low, and you can correct it on Tuesday.

{{SK:h5_forecast|Each guess is corrected by the next one. Only the last one is corrected by the weather.}}

> [!PAPER] Sutton (1988), Learning to Predict by the Methods of Temporal Differences · Abstract · page 9
> [![The abstract of Sutton's 1988 paper, with difference between temporally successive predictions and Samuel's checker player highlighted](/img/writings/history/h-sutton88.png)](/img/writings/history/h-sutton88.png)
>
> **What it says:** conventional methods assign credit "by means of the difference between predicted and actual outcomes". The new methods use "the difference between temporally successive predictions". Such methods had appeared in "Samuel's checker player" and elsewhere, but had "remained poorly understood".
>
> **What it means:**
>
> The old way waits for the final outcome and compares every prediction with it. TD compares each prediction with the very next one. That lets an agent learn during a game, not only at the end. Sutton also proved for some special cases that it arrives at the right values.

He gave credit to Samuel. Later he and Barto also found an [earlier rule of this kind](http://incompleteideas.net/book/RLbook2020.pdf), by Ian Witten, sent to a journal in 1974. The update fits in one line:

$$
V(s) \leftarrow V(s) + \alpha \big[\, r + \gamma\, V(s') - V(s) \,\big]
$$

The agent was in state $$s$$, got reward $$r$$, and landed in $$s'$$. The bracket is the **TD error**: what the agent now believes, $$r + \gamma V(s')$$, minus what it believed before, $$V(s)$$. The **learning rate** $$\alpha$$ (alpha), between 0 and 1, sets how far to move toward the new belief. The arrow means "replace with".

> [!DEFINITION] TD error
> The difference $$\delta = r + \gamma V(s') - V(s)$$ between the reward plus the estimated value of the next state, and the estimated value of the current state. It is positive when things went better than expected and negative when they went worse.

Take the [corridor of five cells](reinforcement-learning-history.md#the-value-of-a-state), with a goal at the right end. Every value is 0 and $$\alpha = 0.5$$. The agent steps from cell 3 into the goal and gets 1. The TD error is $$1 + 0.9 \times 0 - 0 = 1$$, so $$V(3)$$ becomes 0.5. 

In the next episode, it steps from cell 2 to cell 3 with reward 0. Now the error is $$0 + 0.9 \times 0.5 - 0 = 0.45$$, so $$V(2)$$ becomes 0.225. The good news travels backwards, one step per visit, with no model of the world at all.

### The same signal in the brain

In 1997, Wolfram Schultz, Peter Dayan and Read Montague put this equation beside [recordings from monkeys](https://doi.org/10.1126/science.275.5306.1593). Certain nerve cells, which use the substance dopamine, fired when a drop of juice came as a surprise.

After training, a light announced the juice. Now the burst came at the light, and no longer at the juice. When the promised juice did not come, they became quieter than normal at that moment.

{{SK:h5_dopamine|The cells do not report the reward. They report a change for the better or the worse, in the reward or in what is expected next.}}

That is the pattern of the TD error. Mathematics written for machines had described a part of the brain. How much more dopamine does is still a field of research.

We ran the rule on a light and a drop of juice.

{{SCENE:ds_h5_surprise|The TD rule on a light that announces juice. Each row is one trial, and each bar is the surprise at one moment. The surprise starts at the juice and moves back to the light. Press "No juice" to see the bar that points down.}}

## 1989: how might the animals learn it?

Christopher Watkins at Cambridge came from the other side, from the biology of behaviour. Biologists used Bellman's equation to compute what an animal *should* do. But no bird solves such equations. His thesis asks:

> "But how might the animals themselves learn optimal policies from their experience?"
>
> Christopher Watkins, [Learning from Delayed Rewards](https://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf), summary, 1989

His answer was to give a value to each *action* in a state, and not only to the state. Then the animal needs no map of the world. It looks at its actions and takes the one with the highest number.

In 1992 he and Peter Dayan [proved](https://doi.org/10.1007/BF00992698) that the numbers become right. The proof is for a table with a finite number of entries. Every pair must be tried again and again. And the steps must shrink, but not too fast: $$1, \tfrac{1}{2}, \tfrac{1}{3}, \dots$$ for the visits to one pair is a good choice.

> [!DEFINITION] Action value (Q-value)
> $$Q^{\pi}(s, a)$$ is the expected return if the agent takes action $$a$$ in state $$s$$ and then follows the policy $$\pi$$. $$Q^{*}(s, a)$$ is the same, but with the best policy afterwards. "Q" is for quality.

In our corridor, take "right" in cell 2. If the agent then moves at random, $$Q^{\pi}$$ is $$0.9 \times 0.5 = 0.45$$. If it then plays perfectly, $$Q^{*}$$ is $$0.9 \times 1 = 0.9$$. Q-learning looks for the second one.

So $$V$$ has one number for cell 2. $$Q$$ has two: one for "left" and one for "right".

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \big[\, r + \gamma \max_{a'} Q(s', a') - Q(s, a) \,\big]
$$

This is the TD update with one change. The target uses $$\max_{a'} Q(s', a')$$, the value of the best action in the next state, whatever action the agent will really take. If $$s'$$ ends the episode, nothing follows, and this term is 0. So the agent can explore at random and still learn the values of the best policy. Methods with this property are called **off-policy**.

> [!DEFINITION] Off-policy learning
> Learning about one policy (usually the best one) from actions chosen by a different policy (for example an exploring one). Q-learning is off-policy. **SARSA** (Gavin Rummery and Mahesan Niranjan, 1994) is the on-policy version: its target uses the action the agent really takes next.

{{FIG:old5_6|A Q-table holds one number per state and action. The update moves one entry part of the way toward "reward now plus the best value next". This is the third update that changed the table in our run.}}

We ran Q-learning on the corridor for 500 episodes with $$\alpha = 0.5$$ and $$\varepsilon = 0.2$$. In the first episode the agent wandered into the pit, so $$Q(1, \text{left})$$ became $$-0.5$$. In the second it reached the goal from cell 3, so $$Q(3, \text{right})$$ became 0.5. In the third, the update in the figure set $$Q(2, \text{right})$$ to 0.225.

Our step size stays at 0.5, which the proof does not cover. It works here because nothing in the corridor is random. After 500 episodes, every entry was within 0.0078 of the exact values from value iteration, and the greedy policy was "right" in every cell.

## 1992: a program teaches itself backgammon

Backgammon has dice and about $$10^{20}$$ positions. No table can hold them. At IBM, Gerald Tesauro replaced the table with a small neural network. It looked at a board and predicted the result. The program, **TD-Gammon**, played against itself and learned from the TD error after every move. (Its rule, TD(λ), also corrects somewhat older guesses each time.)

> [!DEFINITION] Self-play
> Training an agent by letting it play games against copies of itself. As the agent improves, so does its opponent. It does not always work: a player can also forget how to beat an older version.

At the start, both sides moved at random, and a game could last for thousands of steps. Nobody could be sure that anything would come of it:

> "Initially, this methodology would appear unlikely to produce any sensible learning, because random strategy is exceedingly bad"
>
> Gerald Tesauro, [Temporal Difference Learning and TD-Gammon](https://www.bkgm.com/articles/tesauro/tdl.html), 1995

Yet it learned. With the plain board as its only input, it came level with Neurogammon, his older program that had studied the moves of experts. Then he added the hand-made signs of Neurogammon to the input, and it became much stronger. Version 2.1 played 40 games against the former world champion Bill Robertie and lost by a single point.

You may read that this program had "no expert knowledge". That is true for the first experiments only. For the strong versions, a person had chosen some of the inputs. A program without any such help came 25 years later, in [Go](history-self-play-and-robots.md).

## 1992 to 2000: change the choices directly

### REINFORCE

There is a second road, without values. Think of a basketball player. When the ball goes in, the last motion becomes a little more likely. In 1992 Ronald Williams showed how to do this [with neural networks](https://doi.org/10.1007/BF00992696), and called it **REINFORCE**.

> [!DEFINITION] Policy gradient
> A method that represents the policy with parameters $$\theta$$, for example the weights of a network. It changes them by gradient ascent on the expected return, so actions that led to high returns become more likely.

$$
\nabla_{\theta} J(\theta) = \mathbb{E}_{\pi_\theta} \Big[\, \sum_{t=0}^{T-1} \gamma^t\, G_t \, \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t) \,\Big]
$$

$$J(\theta)$$ is the expected return of the policy with parameters $$\theta$$. $$\nabla_\theta$$ means "the gradient with respect to $$\theta$$": the direction in parameter space that increases a quantity fastest. $$\log \pi_\theta(a_t \mid s_t)$$ is the log-probability of the action the agent took. $$G_t$$ is the return that followed. $$\mathbb{E}_{\pi_\theta}$$ means "on average over episodes played with this policy".

The sum runs over all $$T$$ steps of an episode, so every action gets its own push. Most programs leave out the factor $$\gamma^t$$. That is simpler, but for $$\gamma$$ below 1 it is no longer the exact gradient.

Read it as an instruction. Find the direction that makes the action you took more likely, and step that way in proportion to how good the outcome was. A big return gives a big push. A return of 0 gives no push at all.

An example shows the effect: one good result with arm B lifts its chance from 0.5 to 0.525. Here is how.

Take the two slot machines again, with a policy that picks an arm by softmax over two numbers $$\theta = (\theta_A, \theta_B)$$. Both start at 0, so each arm has probability 0.5. The agent pulls B and gets a reward of 1. For softmax, the gradient of $$\log \pi(B)$$ is $$(0 - \pi(A),\; 1 - \pi(B)) = (-0.5, 0.5)$$. With a learning rate of 0.1, $$\theta$$ becomes $$(-0.05, 0.05)$$, and the probability of B becomes $$e^{0.05} / (e^{-0.05} + e^{0.05}) = 0.525$$.

### The baseline and the advantage

If every reward is positive, every try pushes its own action up, even a poor one. Only the sizes differ. That is slow and noisy. So subtract a **baseline** $$b$$, such as the average reward so far, and use $$G_t - b$$. Williams showed that the gradient stays correct on average. There is one condition: $$b$$ must not depend on the action that was just taken.

With $$b = 0.5$$, the pull of B with reward 1 now gives a push of $$0.5$$ in place of 1, and $$\pi(B)$$ moves to 0.5125. A pull of A with reward 0 gives $$0 - 0.5 = -0.5$$: A becomes less likely, and B rises to the same 0.5125. A bad result now teaches as much as a good one. In our 500 simulated runs, $$b$$ was not fixed: it started at 0 and followed the average reward. It cut the variance of the gradient estimate for B from 0.1140 to 0.0711. (That is over the first 50 pulls, before the learning rate.) Both versions ended with a probability for B of about 0.93 (0.929 and 0.934).

A good baseline is the critic's own opinion, $$V(s)$$. What remains is the **advantage**:

> [!DEFINITION] Advantage
> $$A^{\pi}(s, a) = Q^{\pi}(s, a) - V^{\pi}(s)$$: how much better action $$a$$ is than the average action in state $$s$$. A positive advantage means "better than usual". It is the signal that almost every modern policy method uses.

A **critic** can estimate the advantage from a single step, with the TD error from before.

$$
A(s, a) \approx r + \gamma\, V(s') - V(s)
$$

Say the critic believes $$V(s) = 0.5$$ and $$V(s') = 0.81$$, and the step gave reward 0. The estimate of the advantage is $$0 + 0.9 \times 0.81 - 0.5 = 0.229$$: this action was a bit better than the critic expected, so the actor makes it more likely. The actor learns the policy, and the critic learns the values that judge it. That is the design of 1983 again.

In 1999 Sutton, David McAllester, Satinder Singh and Yishay Mansour [gave it a theory](https://proceedings.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf). Their **policy gradient theorem** says that the return $$G_t$$ may be replaced by the action value $$Q^{\pi}(s, a)$$. Under strict conditions this stays correct when the critic is only an approximation. A large network does not meet them, so in practice there is some error.

## What came of it, and what may come next

In 1998 Sutton and Barto put these ideas in a textbook, and a second edition followed in 2018. On 5 March 2025 they were named the winners of the [2024 Turing Award](https://awards.acm.org/about/2024-turing), often called the Nobel Prize of computing. The reason given was "developing the conceptual and algorithmic foundations of reinforcement learning".

<figure class="narrow"><img src="/img/writings/history/img-sutton.jpg" alt="Richard Sutton speaking, with grey hair and a beard" loading="lazy" /><figcaption>Richard Sutton in 2016. Photo: Steve Jurvetson, CC BY 2.0, via Wikimedia Commons.</figcaption></figure>

The advantage and the critic are still used when language models learn from rewards. One question from 1992 stayed open for twenty years. TD-Gammon worked with a neural network, and many other tries did not. Was it luck, or the dice of backgammon? The next page has part of the answer.

> [!NOTE] A thought
> Three roads met here: an odd theory of the brain, the biology of behaviour, and the mathematics of control. Klopf's question started the work, although the answer became something else. We take from this that an odd question can be worth more than its first answer.

> [!TAKEAWAYS]
> - TD learning corrects each guess with the next one. The surprise, $$r + \gamma V(s') - V(s)$$, is the signal.
> - Dopamine cells in monkeys fire in a pattern like this surprise.
> - Q-learning gives a value to each action, so no model of the world is needed.
> - Policy gradients make good actions more likely directly. A baseline or a critic makes the signal less noisy.

## Check yourself

<details><summary>The critic says V(s) = 0.8. The step gives reward 0 and leads to a state with V = 0.5, and γ = 0.9. Was it a good step?</summary>

No. The TD error is $$0 + 0.9 \times 0.5 - 0.8 = -0.35$$. It went worse than expected, so the actor makes this action less likely.

</details>

<details><summary>A reward comes exactly as expected, and the next state is as good as expected. What does TD learning change?</summary>

Nothing. The TD error is 0. The dopamine cells in the experiment also gave no extra burst for a juice that was announced.

</details>

<details><summary>You get no reward in a step. Can the TD error still be positive?</summary>

Yes, if the new state is better than you expected. In the corridor, the step from cell 2 to cell 3 gave no reward, but the TD error was 0.45.

</details>

<details><summary>Why can Q-learning act without a model of the world?</summary>

It stores a number for each action in each state. To act, it compares those numbers. It does not need to predict where an action leads.

</details>

<details><summary>What is wrong with "TD-Gammon had no expert knowledge"?</summary>

The first version with the plain board had none, and it came level with Neurogammon. The versions that played near the level of champions also used inputs that a person had designed.

</details>

Next: [Pixels and Small Steps](history-deep-reinforcement-learning.md) tells how a small company in London made these methods work with deep networks. It began with an old games console.

<!--PAGE
slug: history-deep-reinforcement-learning
title: "Pixels and Small Steps: Deep Reinforcement Learning"
description: "How a young company in London taught one kind of network to play 49 Atari games from the screen, and how a clipped step called PPO made learning steadier, from 2013 to 2020."
-->

Demis Hassabis learned chess when he was four. On training camps he practised against early chess computers, and soon the machine interested him more than the game. He started a games company, and in 2010 he was one of the founders of a company in London, DeepMind. In 2024 he shared the Nobel Prize in Chemistry for work on proteins. In an interview for the prize he told what games had been for him. One use was this:

> "with DeepMind and my AI company actually using games as a test bed, a proving ground for the AI systems to learn and see if these learning algorithms could work."
>
> Demis Hassabis, [Nobel Prize interview](https://www.nobelprize.org/prizes/chemistry/2024/hassabis/1924974-transcript-from-an-interview-with-demis-hassabis/), 2024, prize in chemistry

The first proving ground was a games console from 1977. This page tells how a network learned to play from the screen, and why that had failed for so long. Then it tells how people learned to take careful steps.

> [!TIP] The whole idea in one minute
> The [Q-values of 1989](history-learning-from-surprise.md#1989-how-might-the-animals-learn-it) were kept in a table. **DQN** lets a deep network compute them from pixels. Two repairs make it much more stable: a memory of old steps, and a frozen copy of the network that sets the targets. For robots with smooth movements, **policy gradients** work better, but one large step can ruin them. **PPO** takes away the reward for large steps with a simple clip.

## 2013 to 2015: one design, 49 games

### From tables to networks

The corridor of the last page has six Q-values. An Atari screen has 210 by 160 pixels with 128 possible colours. No table can hold that, so a neural network must compute $$Q(s, a)$$. TD-Gammon had used a network to judge positions, but with other tasks the learning often became unstable, and the values ran away.

> [!DEFINITION] Function approximation
> Using a function with parameters, such as a neural network, to estimate values or a policy. It replaces a table with one entry per state. It lets the agent handle states it has never seen, but learning becomes less stable.

<figure><img src="/img/writings/history/img-atari.jpg" alt="A wood-panelled Atari 2600 games console with a joystick beside it" loading="lazy" /><figcaption>An Atari 2600 console from 1977. Its games became the standard test for reinforcement learning from pixels. Photo: Evan-Amos, public domain, via Wikimedia Commons.</figcaption></figure>

In December 2013 Volodymyr Mnih and colleagues at DeepMind posted [a paper](https://arxiv.org/abs/1312.5602) about a deep Q-network, **DQN**, that played seven Atari games. In February 2015 a longer paper in *Nature* tested it on 49. Each game got its own network, trained from zero, but the design and the settings were always the same. Set random play to 0% and a professional games tester to 100%. On that scale, DQN reached more than 75% in 29 games.

> [!PAPER] Mnih et al. (2015), Human-level control through deep reinforcement learning · Figure 1 · page 2
> [![Figure 1 of the DQN paper: an Atari screen feeds convolution layers and then fully connected layers, with one output per joystick action](/img/writings/history/h-dqn-fig.png)](/img/writings/history/h-dqn-fig.png)
>
> **What it says:** a "schematic illustration of the convolutional neural network". The input is "an 84 × 84 × 4 image", followed by "three convolutional layers" and "two fully connected layers with a single output for each valid action".
>
> **What it means:**
>
> The network sees the last four frames, so it can tell which way the ball moves. It outputs one Q-value per joystick action, so a single forward pass scores every action at once. The image goes in at the left; the right column of buttons is the Q-table, now computed instead of stored.

### Why it had failed

The paper names the reasons. The pictures of a game follow each other and look almost the same. A small change of the values can change the whole behaviour. And the network chases a target that it moves itself. There were two repairs. The paper of 2013 had the first, and the one of 2015 added the second.

The first is **experience replay**, an idea of [Long-Ji Lin](https://doi.org/10.1007/BF00992699) from 1992. The agent keeps its last steps in a memory, here 1 million frames, and learns from random ones.

The authors call it "biologically inspired". In sleep and rest, the brain seems to play back recent experiences.

{{SK:h5_replay|In order, the pages of a diary are almost the same. Mixed, each lesson brings something different.}}

This does not destroy the movement. The four frames inside one step stay in order. Only the steps are mixed.

Compare the two ways to choose the pages of a lesson.

{{SCENE:ds_h5_diary|A toy diary of 40 pages. Each colour is one place in a game, and a lesson uses eight pages. In order, a lesson shows one place only. Press "At random": now every lesson has pages from all over the diary.}}

The second is a **target network**: a frozen copy of the Q-network that computes the targets, updated only every so often. Without it, every update changes the target too, like a dog chasing its own tail.

$$
L(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \Big[ \big(\, r + \gamma \max_{a'} Q(s', a'; \theta^{-}) - Q(s, a; \theta) \,\big)^2 \Big]
$$

$$\theta$$ are the weights of the Q-network and $$\theta^{-}$$ the weights of the frozen copy. $$\mathcal{D}$$ is the replay memory, and $$\sim$$ means "sampled from". The term in the large brackets is the TD error of Q-learning, squared. Training lowers this loss by gradient descent on $$\theta$$ only. If the game ends with this step, the target is only $$r$$. The real program also cut every reward to $$-1$$, 0 or $$+1$$ and limited large errors.

Say the frozen network scores the three actions in the next state as 0.6, 1.4 and 0.9. The reward is 0.5, and the online network says $$Q(s, a) = 1.2$$. The target is $$0.5 + 0.9 \times 1.4 = 1.76$$. The loss is $$(1.76 - 1.2)^2 = 0.3136$$, and the gradient pulls $$Q(s, a)$$ up toward 1.76.

{{FIG:old5_8|The two fixes of DQN. The replay buffer breaks the chain of similar frames by training on random old steps. The frozen target network keeps the target from moving at every step. The 1-million-frame memory is the size the 2015 Nature paper reports.}}

### Do the two repairs really matter?

We tried it small. In our game, a ball falls through a picture of 10 by 10 pixels, and a bar at the bottom must catch it. A random player catches 30.3%. We trained four versions of a tiny DQN, five times each, all with the same number of steps.

[![Terminal: the share of balls that four versions of a small DQN catch](/img/writings/history/h5_dqn-run.png)](/img/writings/history/h5_dqn-run.png)

{{FIG:h5_dqn|Average of five runs for each version. The two lines with replay learn faster and end higher.}}

With replay, the network catches 99.2% at the end, and 99.5% with both repairs. Without replay it stays at 93.7%, and the runs differ: with the frozen copy alone (92.2% on average), one of the five ends at 75%.

So the memory helps a lot here, and the frozen copy makes no clear difference. That is less than the paper found. It tested both on five Atari games, and both helped. Our game is tiny, lasts nine steps and pays at the end of each fall, so the target has little time to run away. A small test can confirm an idea. It cannot show that a repair is useless.

### What came after

The years after brought more repairs. [Double DQN](https://arxiv.org/abs/1509.06461) in 2015 reduced the habit to overestimate values. One network picks the best next action, and the frozen one says what it is worth. [Rainbow](https://arxiv.org/abs/1710.02298) in 2017 joined six such improvements. One famous game, *Montezuma's Revenge*, stayed hard, because the first reward comes only after a long plan. In 2020 [Agent57](https://arxiv.org/abs/2003.13350) was the first to pass the usual human score on all 57 games of the test.

## 2015 to 2017: steps that do not break things

Q-learning picks the action with the highest value. That works for a joystick with 18 choices. The joints of a robot move smoothly, and there is no list of actions to compare. Policy gradients can do this. The policy then gives a bell curve over all movements, and $$\pi(a \mid s)$$ is the height of the curve at $$a$$.

But they had a problem of their own. One step too large could wreck a good policy. The wrecked policy then collected bad data, and learning never came back.

### A3C and TRPO

In 2016 the DeepMind team published [A3C](https://arxiv.org/abs/1602.01783), an actor-critic with many copies of the agent. Each played its own copy of the game at the same time, so the data were mixed without a memory. On Atari, its average score beat the best earlier method in half the training time. It used 16 processor cores and no graphics card. A few very high scores lift that average: in the median game, the older method stayed ahead.

In Berkeley, John Schulman, Sergey Levine, Pieter Abbeel and others worked on the size of the step. In 2015 they published [trust region policy optimisation](https://arxiv.org/abs/1502.05477), **TRPO**: improve the policy, but stay close to the old one. "Close" is measured with the KL divergence, a number that says how different two sets of probabilities are. It was stable, but slow and hard to program.

> [!DEFINITION] Trust region
> A limit on how far one update may move the policy, measured as a distance between the old and new action probabilities. Inside the region, the local estimate of the improvement can be trusted.

### PPO: the clip

In July 2017 Schulman and colleagues, now at OpenAI, published **proximal policy optimisation**, PPO. It reaches the same goal with a trick that fits in a few lines. First compute how much more or less likely the new policy makes an action than the old one did:

$$
r_t(\theta) = \frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_\text{old}}(a_t \mid s_t)}
$$

Careful: this $$r_t(\theta)$$ is a *ratio*, not a reward. The paper uses the same letter. If the old policy gave an action probability 0.20 and the new one gives 0.30, the ratio is $$0.30 / 0.20 = 1.5$$. A ratio of 1 means no change. PPO then takes away the gain from pushing this ratio far.

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \Big[ \min\big(\, r_t(\theta)\, \hat{A}_t,\;\; \text{clip}\big(r_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\big)\, \hat{A}_t \,\big) \Big]
$$

$$\hat{A}_t$$ is the estimated advantage of the action at step $$t$$. $$\text{clip}(r, 1 - \epsilon, 1 + \epsilon)$$ forces the ratio into the range $$[1 - \epsilon, 1 + \epsilon]$$, and $$\epsilon$$ (epsilon) is usually 0.2. $$\mathbb{E}_t$$ is the average over the steps in a batch. The $$\min$$ takes the smaller of the clipped and the unclipped term. The agent maximises this objective.

{{SK:h5_leash|The clip is a leash. It limits what you gain by going far. It does not limit what you lose.}}

> [!PAPER] Schulman et al. (2017), Proximal Policy Optimization Algorithms · §3 · page 3
> [![Equation 7 of the PPO paper, the clipped objective, with removes the incentive for moving and pessimistic bound highlighted](/img/writings/history/h-ppo-clip.png)](/img/writings/history/h-ppo-clip.png)
>
> **What it says:** clipping the probability ratio "removes the incentive for moving $$r_t$$ outside of the interval $$[1-\epsilon, 1+\epsilon]$$". Taking the minimum makes the objective "a lower bound (i.e., a pessimistic bound) on the unclipped objective".
>
> **What it means:**
>
> "Pessimistic" is the key word. When a change would help, PPO counts the gain only up to the clip, so there is no reason to move further. When a change would hurt, PPO counts the full loss. So the same batch of data can be reused for several epochs.
>
> Then the new policy becomes the old one, and the agent collects fresh data. The clip is not a hard wall. The policy can still move too far, because all actions share the same weights.

Put in a few numbers:

| Advantage | Ratio | Without the clip | With the clip | PPO takes the smaller |
|---|---|---|---|---|
| $$+1$$ | 1.5 | 1.5 | 1.2 | **1.2** |
| $$+1$$ | 0.5 | 0.5 | 0.8 | **0.5** |
| $$-1$$ | 1.5 | $$-1.5$$ | $$-1.2$$ | $$\mathbf{-1.5}$$ |

In the first row the count stops at 1.2. It was 1 at the start, so the most that can be won is 0.2. In the second, a good action became too rare, and the gradient still pushes it back up. In the third, a bad action became more likely. The loss counts in full, so the policy is pulled back hard.

{{FIG:old5_9|At r = 1.5 a good action scores 1.2, not 1.5, and a bad action scores −1.5, not −1.2. The clip limits gains, never losses.}}

> [!PAPER] Schulman et al. (2017), Proximal Policy Optimization Algorithms · Figure 1 · page 3
> [![Figure 1 of the PPO paper: two plots of the clipped objective against the probability ratio, rising then flat for positive advantage, flat then falling for negative advantage](/img/writings/history/h-ppo-fig.png)](/img/writings/history/h-ppo-fig.png)
>
> **What it says:** the plots show "one term (i.e., a single timestep) of the surrogate function $$L^{CLIP}$$ as a function of the probability ratio $$r$$, for positive advantages (left) and negative advantages (right)". The red circle is the start, $$r = 1$$.
>
> **What it means:**
>
> These are the same shapes as our chart, drawn by the authors. The flat parts are where the gradient is zero, so this one sample pushes no further. Other samples still can. The paper says PPO is "much simpler to implement" than TRPO, and this one picture is most of the reason. Five years later, PPO was the algorithm in the third stage of RLHF, reinforcement learning from human feedback.

PPO usually estimates advantages with [**generalised advantage estimation**](https://arxiv.org/abs/1506.02438) (GAE), from Schulman and colleagues in 2015. It starts at the last step, with nothing after it, and works back. It never crosses from one episode into the next:

$$
\hat{A}_t = \delta_t + \gamma \lambda\, \hat{A}_{t+1}
$$

$$\delta_t$$ is the TD error of step $$t$$. The number $$\lambda$$ (lambda), between 0 and 1, says how much the later surprises count. Take two last steps with TD errors 0.2 and 0.5, $$\gamma = 0.9$$ and $$\lambda = 0.95$$. The first advantage is $$0.2 + 0.9 \times 0.95 \times 0.5 = 0.6275$$. A smaller $$\lambda$$ gives less noise, but trusts the critic more.

For robots, [**soft actor-critic**](https://arxiv.org/abs/1801.01290) (Tuomas Haarnoja and colleagues, 2018) became a strong alternative. It rewards the policy for staying random where it can, which helps exploration.

## What came of it, and what may come next

PPO had a surprising second life. In 2022 the team behind InstructGPT used it to teach a language model what people prefer, and [ChatGPT](history-scale-and-chatgpt.md) came from that line. The state is the text so far, and the action is the next token. The reward comes at the end: a second model, trained on human choices, scores the whole answer. A small penalty at each token keeps the model close to where it started. [How Models Are Trained Today](how-models-are-trained-today.md) tells that story.

| Word on these pages | What it is in a chat model |
|---|---|
| State | The question and the text so far |
| Action | The next token |
| Policy | The chances of all possible next tokens |
| Reward | A score for the finished answer |
| Advantage | How much better the answer was than expected |
| Ratio and clip | A limit on the gain from changing the chance of a token |

Two questions remain. These methods need huge amounts of experience: DQN took 50 million steps of four frames in each game, about 38 days of play. People need minutes. And an agent that is perfect in one game often knows nothing in the next. Nobody has fully solved either.

> [!NOTE] A thought
> DQN and PPO have something in common. Neither brought a new theory of learning. Each found out *why* the old method broke, and added the smallest thing that stopped it. That work rarely looks brilliant on paper. We think it is where much of the progress comes from, and that it is a good habit for anyone who trains models.

> [!TAKEAWAYS]
> - DQN computes Q-values with a deep network, straight from the pixels. The same design and settings learned 49 games, one network for each.
> - Experience replay mixes old steps, and a frozen target network keeps the goal still for a while.
> - Policy gradients suit smooth movements, but one large step can ruin the policy.
> - PPO clips the gain from a large change. It is simple and usually stable, and it later trained chat models.

## Check yourself

<details><summary>The frozen network says 0.2, 0.7 and 0.4 for the next state. The reward is 1 and γ = 0.9. What is the target?</summary>

$$1 + 0.9 \times 0.7 = 1.63$$. The largest of the three values counts.

</details>

<details><summary>Why does DQN learn from random old steps and not from the newest ones?</summary>

The newest steps look almost the same, so the network would learn one situation and forget others. Random old steps are more different from each other. Each step can also be used many times.

</details>

<details><summary>A good action has ratio 1.3 and ε = 0.2. What does PPO count for an advantage of +1?</summary>

The clip limits the ratio to 1.2. The smaller of 1.3 and 1.2 is 1.2. The gradient is zero there, so there is no push to go further.

</details>

<details><summary>And if the advantage of that action is −1?</summary>

Then the terms are $$-1.3$$ and $$-1.2$$, and the smaller one is $$-1.3$$. The full loss counts, and the policy is pulled back.

</details>

Next: what if the best teacher is yourself? [Its Own Teacher](history-self-play-and-robots.md) tells of programs that became the best in the world with nothing but the rules.

<!--PAGE
slug: history-self-play-and-robots
title: "Its Own Teacher: Self-Play, Robots and the Bitter Lesson"
description: "How AlphaGo Zero and AlphaZero learned from nothing but the rules, how robots practise in thousands of made-up worlds, and what Richard Sutton thinks we should learn from it, from 2016 to 2026."
-->

In March 2016, AlphaGo beat Lee Sedol, one of the best Go players in the world. [From Go to Proteins](history-alphago-and-alphafold.md) tells that story. But AlphaGo had first studied a large number of human games. Its makers at DeepMind wanted to know if it needed them.

In October 2017 David Silver and his colleagues gave the answer. A new program got the rules of Go and nothing else. Its first moves were random. After three days of games against itself, it met the version that had beaten Lee Sedol. It won 100 games to 0.

This page tells how a program can be its own teacher. Then it follows the same family of methods to robots and to mathematics, and asks what may come next.

> [!TIP] The whole idea in one minute
> A player that thinks ahead is stronger than the same player without thinking. The network suggests moves, and a search looks ahead and finds better ones. Then the network learns from the search, and it starts again. That is **self-play with search**. Robots get a different trick: they practise in thousands of slightly wrong simulations, until the real world is only one more. The open problem is the reward: in most of life, nobody can write it down.

## 2016: AlphaGo learns from people, then from itself

> [!PAPER] Silver et al. (2016), Mastering the game of Go with deep neural networks and tree search · Figure 1 · page 485
> [![Figure 1 of the AlphaGo paper: a rollout policy and an SL policy network trained by classification on human positions, an RL policy network improved by policy gradient, and a value network trained by regression on self-play positions, with drawings of the policy and value networks over a Go board](/img/writings/history/h-alphago-fig.png)](/img/writings/history/h-alphago-fig.png)
>
> **What it says:** the "neural network training pipeline and architecture". The supervised policy network is trained "to predict human expert moves". The RL policy network "is then improved by policy gradient learning to maximize the outcome". A value network "is trained by regression to predict the expected outcome".
>
> **What it means:**
>
> Read panel a from left to right: imitation first, then reinforcement, then a judge. The arrow marked "Policy gradient" is REINFORCE at the scale of a Go board. The same paper reports a 99.8% win rate against other Go programs and a 5 to 0 win over the European champion Fan Hui.

## 2017: AlphaGo Zero, no human games

AlphaGo Zero dropped the human games, the hand-made inputs and the separate networks. One network has two outputs: which move, and who will win. The search does the teaching.

> [!PAPER] Silver et al. (2017), Mastering the Game of Go without Human Knowledge · Abstract · page 1
> [![The AlphaGo Zero abstract, with tabula rasa, without human data, guidance, or domain knowledge beyond game rules, AlphaGo becomes its own teacher and 100-0 against the previously published highlighted](/img/writings/history/h-agz-abs.png)](/img/writings/history/h-agz-abs.png)
>
> **What it says:** the algorithm is "based solely on reinforcement learning, without human data, guidance, or domain knowledge beyond game rules". "AlphaGo becomes its own teacher". Starting "tabula rasa", it won "100-0 against the previously published, champion-defeating AlphaGo".
>
> **What it means:**
>
> "Tabula rasa" is Latin for a blank slate. Human games had been a crutch, and also a ceiling. The paper reports that training ran for about three days and produced 4.9 million self-play games.

{{SK:h5_mirror|The network helps the search, and the search corrects the network. After many rounds both are strong.}}

### How the search chooses

The search is a **Monte Carlo tree search** (MCTS). It grows a tree of possible futures, one path for each **simulation**. The rule below only says which move to *examine* next. The program later *plays* a move that was examined often.

> [!DEFINITION] Monte Carlo tree search (MCTS)
> A search that grows a tree of possible moves step by step. Each simulation walks down the tree, picking moves that look promising or are still unexplored. It scores the new position and passes the score back up the path. What is good for one player is bad for the other, so the sign changes at each move. The move with the most visits counts as the best.

$$
a = \arg\max_{a} \left[\, Q(s, a) + c_{\text{puct}}\, P(s, a)\, \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)} \,\right]
$$

$$Q(s, a)$$ is the average value found so far below move $$a$$, for the player who moves. $$P(s, a)$$ is the network's prior probability for the move. $$N(s, a)$$ counts how often the search has tried the move, and $$\sum_b N(s, b)$$ counts all visits to this position. The second term is an exploration bonus, like the bonus in the bandit rule. It is large for moves the network likes but the search has rarely tried, and $$c_{\text{puct}}$$ sets its weight.

Take three moves and $$c_{\text{puct}} = 1.5$$, with 12 visits so far. Move a has $$Q = 0.50$$, prior 0.6 and 10 visits, for a score of $$0.50 + 0.2834 = 0.7834$$. Move b has $$Q = 0.40$$, prior 0.3 and 2 visits, for $$0.40 + 0.5196 = 0.9196$$. Move c has prior 0.1, has never been tried ($$Q = 0$$) and scores 0.5196. The search tries move b next: its value is lower, but it is under-explored.

{{SCENE:ds_h5_scores|The three moves of the example as towers: blue is the value, orange the bonus. Each look goes to the tallest tower and makes its bonus smaller. Even move c gets one look in the end. Press "After 12 visits" for the numbers of the text.}}

{{FIG:old5_10|Policy improvement and policy evaluation, the two halves of Bellman's dynamic programming, here done by a search and a network. 800 simulations per move is the setting reported for AlphaZero.}}

### How the network learns

After the search, the shares of the visits (in the simplest setting) are a new policy $$\pi$$, usually a better one. Visits of 10, 2 and 0 give 0.83, 0.17 and 0. The end of the game gives the result $$z$$, seen by the player to move in that position. The network learns both with one loss.

$$
\ell = (z - v)^2 - \boldsymbol{\pi}^{\top} \log \mathbf{p} + c\, \lVert \theta \rVert^2
$$

$$v$$ is the network's value prediction and $$z$$ the real result, $$+1$$ for a win, 0 for a draw and $$-1$$ for a loss. So the first term is a squared error. $$\mathbf{p}$$ is the network's move probabilities and $$\boldsymbol{\pi}$$ the search's. The second term is the cross-entropy between them, which pulls the network toward the search. The last term is **L2 regularisation**: a small penalty on large weights, with strength $$c$$, which keeps the network from overfitting.

Say the game was won ($$z = 1$$) and the network predicted $$v = 0.6$$: the value term is $$(1 - 0.6)^2 = 0.16$$. The search visited three moves in the proportions 0.7, 0.2 and 0.1, and the network gave them 0.5, 0.3 and 0.2. The policy term is $$-(0.7 \ln 0.5 + 0.2 \ln 0.3 + 0.1 \ln 0.2) = 0.8869$$. The total, before the weight penalty, is 1.0469. Each training step lowers it a little.

### AlphaZero: one method, three games

In December 2017 the same team posted **AlphaZero**. It used nearly the same method for chess, shogi (Japanese chess) and Go.

> [!PAPER] Silver et al. (2017), Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm · Abstract · page 1
> [![The AlphaZero abstract, with given no domain knowledge except the game rules and within 24 hours highlighted](/img/writings/history/h-alphazero.png)](/img/writings/history/h-alphazero.png)
>
> **What it says:** "Starting from random play, and given no domain knowledge except the game rules, AlphaZero achieved within 24 hours a superhuman level of play in the games of chess and shogi (Japanese chess) as well as Go". It "convincingly defeated a world-champion program in each case".
>
> **What it means:**
>
> For decades people had put chess knowledge into programs by hand. AlphaZero had none, and passed Stockfish, the champion program of 2016, after 4 hours. In 100 games it won 28, drew 72 and lost none, with one minute for each move. Those hours are not small: 5,000 special chips played the training games.

| Game | Games against itself | Training time |
|---|---|---|
| Chess | 44 million | 9 hours |
| Shogi | 24 million | 12 hours |
| Go | 21 million | 34 hours |

These are the numbers of Table S3 in the paper.

## A small AlphaZero on this Mac

We built the same loop for noughts and crosses: one small network, a search with 50 simulations a move, and games against itself. It knows the rules. After each round it plays 100 games against a perfect player. Nobody can beat that player, so the best result is to lose none.

[![Terminal: a small AlphaZero loses fewer and fewer games against a perfect player](/img/writings/history/h5_selfplay-run.png)](/img/writings/history/h5_selfplay-run.png)

{{FIG:h5_selfplay|Average of three runs. The same network plays once without thinking and once with the search.}}

At the start, the network alone loses 86.3% of the games. After 600 games against itself it loses 12.3%. Nobody showed it a good move.

With the search it begins at 27.7% and ends at 11.3%. But look at the first step: after 50 games, the search plays *worse* than before. We think that the young network is then sure of wrong things and misleads the search, but this test does not prove it. The line also jumps, because three runs are few. And our player is still not perfect.

## 2019: rules unknown, teams and fog

AlphaZero needed the rules for its search. In November 2019 Julian Schrittwieser and colleagues posted **MuZero**, which learns a model of the game and plans inside it.

> [!DEFINITION] Model-based reinforcement learning
> Reinforcement learning in which the agent learns, or is given, a model that predicts what happens after an action. It can then plan by imagining futures with the model, in place of trying them all in the real world.

> [!PAPER] Schrittwieser et al. (2019), Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model · Figure 1 · page 3
> [![Figure 1 of the MuZero paper: panel A, a search tree over hidden states built with functions h, g and f; panel B, acting in the environment with a search at each step; panel C, training the model by unrolling it along a real trajectory](/img/writings/history/h-muzero-fig.png)](/img/writings/history/h-muzero-fig.png)
>
> **What it says:** "Planning, acting, and training with a learned model." The model has "three connected components for representation, dynamics and prediction". The dynamics function $$g$$ "produces an immediate reward $$r^k$$ and a new hidden state $$s^k$$".
>
> **What it means:**
>
> In panel A, $$h$$ turns the real board into a hidden state, $$g$$ imagines one move ahead, and $$f$$ gives a policy and a value. The hidden states never have to look like a board; they only have to predict rewards, values and policies well. The abstract reports that MuZero matched AlphaZero in Go, chess and shogi "without any knowledge of the game rules", and set a new best average and median over 57 Atari games. In the board games it was still told the legal moves of the real position.

Go and chess show everything to both players. The next two games hide things and run in real time. On 13 April 2019, [OpenAI Five](https://arxiv.org/abs/1912.06680) beat OG, the world champions of Dota 2, a game of five against five. (Only 17 of its heroes were allowed.) It had trained for 10 months, and its method was [PPO](history-deep-reinforcement-learning.md#ppo-the-clip).

In October 2019 DeepMind's [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) reached the level of Grandmaster in StarCraft II, one against one, above 99.8% of the ranked human players. It began with human games, and then a "league" of agents trained against each other, so that none could forget old opponents.

## Robots: practise in a made-up world

You can play millions of games. A real robot breaks, needs a person to set it up again, and cannot run faster than time. So much of robot learning happens in a simulator first. The trouble is the **reality gap**. A policy that is perfect in simulation often fails on the real machine, because friction, weight and delay are slightly different there.

<figure class="narrow"><img src="/img/writings/history/img-shadowhand.jpg" alt="A robot hand with human-like fingers holding a light bulb" loading="lazy" /><figcaption>A Shadow Dexterous Hand, the robot hand OpenAI later trained in simulation. Photo: Richard Greenhill and Hugo Elias of the Shadow Robot Company, CC BY-SA 3.0, via Wikimedia Commons.</figcaption></figure>

> [!PAPER] OpenAI et al. (2018), Learning Dexterous In-Hand Manipulation · Abstract · page 1
> [![The Dactyl abstract, with randomize many of the physical properties and trained entirely in simulation highlighted](/img/writings/history/h-dactyl.png)](/img/writings/history/h-dactyl.png)
>
> **What it says:** training happens "in a simulated environment in which we randomize many of the physical properties of the system like friction coefficients and an object's appearance". The policies "transfer to the physical robot despite being trained entirely in simulation".
>
> **What it means:**
>
> The trick is called **domain randomisation**. If the policy has practised in thousands of slightly different simulated worlds, the real world looks like just one more of them. The paper also says the same distributed RL system trained OpenAI Five. In 2019 [the same hand](https://arxiv.org/abs/1910.07113) turned a Rubik's Cube with a larger version of the method. In ten tries with one fair scramble, it did at least half of the moves six times and all of them twice.

{{SK:h5_worlds|Each simulated world is a little wrong in its own way. The real one is somewhere in the middle of the crowd.}}

Legged robots learned in the same manner. In 2019 a group in Zurich [trained the walking robot ANYmal](https://arxiv.org/abs/1901.08652) in simulation and moved the result to the real machine. In 2023 the drone [Swift](https://www.nature.com/articles/s41586-023-06419-4) raced against three human champions on a real course, and won several races against each. It had learned in a simulator that was corrected with data from real flights.

## Beyond games

Some problems have a clear score and no opponent. In 2022 [AlphaTensor](https://www.nature.com/articles/s41586-022-05172-4) treated the search for a way to multiply matrices as a game for one player. For 4 by 4 matrices it found a way with 47 multiplications, where the method of Volker Strassen from 1969 needs 49. This works in arithmetic modulo 2, where the only numbers are 0 and 1.

In July 2024 [AlphaProof](https://deepmind.google/blog/ai-solves-imo-problems-at-silver-medal-level/) learned to prove theorems in Lean, a language in which a computer checks each step. Together with AlphaGeometry 2 it solved four of the six problems of the International Mathematical Olympiad. That gave 28 of 42 points, the level of a silver medal. ([Paper](https://www.nature.com/articles/s41586-025-09833-y), 2025.) A proof checker is a reward that is very hard to fool, and [today's reasoning models](how-models-are-trained-today.md) use the same idea.

## 2019: the bitter lesson

In March 2019 Richard Sutton put a short essay on his website. It looks back on seventy years. Again and again, people built their own knowledge into a system, and that helped for a while. Then a general method with more computing power passed it. The two methods that keep growing with the computer, he wrote, are search and learning. He ends with a wish:

> "We want AI agents that can discover like we can, not which contain what we have discovered."
>
> Richard Sutton, [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html), 2019, Turing Award 2024

AlphaGo Zero fits the lesson well. Other facts of this page fit less well. AlphaStar began with human games, and AlphaProof began with a language model that had read human text.

## What may come next

Every success on this page had a clear reward: a win, a score, a proof that is right. Most language has no such score. A program can check that a travel plan never uses the same hotel twice, but not that the holiday will be relaxing. In 2017 [a team from OpenAI and DeepMind](https://arxiv.org/abs/1706.03741) took another way. People compared two short video clips, and the reward was *learned* from their choices. That became the bridge to chat models.

Since then, language models learn mostly from human text first and from rewards later. Some think that the order should change. In January 2026 David Silver, who led the work on AlphaGo, explained why he was starting a new company for it:

> "The world needs a place where the full ambition of the reinforcement learning paradigm can flourish."
>
> David Silver, [A Note from Dave](https://www.ineffable.ai/), 15 January 2026

His company wants an agent that learns from its own experience and not from human data. The note itself speaks of "a significant risk of failure". Nobody has shown yet that this works outside of games and other worlds with a clear score.

| Step | What it fixed | What it left open |
|---|---|---|
| Law of effect (1911) | Learning from good and bad results | No account of delayed results |
| Bellman equation, MDPs (1957) | Exact planning over many steps | Needs the full model; too many states |
| Samuel, MENACE (1959, 1961) | Machines that improve by playing | Small games, hand-made features |
| Bandits, ε-greedy, UCB | Rules for when to explore | Only one state |
| TD learning, Q-learning (1988, 1989) | Learning values from experience, no model | Mostly used with tables, one entry per state or action |
| TD-Gammon (1992) | A neural network as the value function | Did not work on many other problems |
| REINFORCE, policy gradient theorem (1992, 1999) | Learning a policy directly; continuous actions | High variance |
| DQN (2013, 2015) | Stable deep Q-learning from pixels | Discrete actions; many frames needed |
| TRPO, PPO (2015, 2017) | Stable, simple policy updates | Still needs a reward function |
| AlphaGo to MuZero (2016 to 2019) | Superhuman play by self-play and search | Needs a simulator or a learned model |
| Sim-to-real (2018, 2019) | Robot skills learned in simulation | The reality gap; costly compute |
| Learned rewards (2017 onward) | Rewards for goals nobody can write down | Reward hacking; human cost |

> [!NOTE] A thought
> Self-play works because the rules of a game can never be wrong. In the world, the "rules" are a reward that some person wrote or learned, and a strong learner will find every hole in it. So we think that the next big step may be less about stronger learners and more about better judges. Thorndike chose the fish and the latch. Somebody still has to choose.

> [!TAKEAWAYS]
> - AlphaGo Zero and AlphaZero learned from the rules alone. The search makes a better move, and the network learns to copy it.
> - MuZero learned its own model for planning. OpenAI Five handled a team, and both it and AlphaStar handled hidden information.
> - Robots practise in many slightly different simulations, so that the real world is one more of them.
> - Sutton's bitter lesson: in the long run, general methods that use more computing win over built-in human knowledge.
> - A clear reward is the condition for all of this. Where nobody can write one, it must be learned from people or checked by a program.

## Check yourself

<details><summary>Why does a network improve when it copies its own search?</summary>

The search looks ahead and sees the results of moves, so its choice is usually better than the first idea of the network. When the network learns that choice, it becomes stronger. The next search then starts from a better player.

</details>

<details><summary>In the example with three moves, move b was examined next although move a had the higher value. Why?</summary>

Move a had 10 visits and move b only 2. The bonus for a move that was tried less often is larger, and here it made the total of b higher.

</details>

<details><summary>Why are the simulated worlds for a robot made different from each other on purpose?</summary>

Nobody knows the exact friction and weight of the real world. If the policy works in many different worlds, it has a good chance to work in the real one.

</details>

<details><summary>Which fact of this page does not fit the bitter lesson so well?</summary>

AlphaStar started from human games, and AlphaProof from a language model that had read human text. Human knowledge was still useful there, as data.

</details>

Key papers: [Sutton 1988](https://doi.org/10.1007/BF00115009), [Watkins and Dayan 1992](https://doi.org/10.1007/BF00992698), [Williams 1992](https://doi.org/10.1007/BF00992696), [DQN 2015](https://doi.org/10.1038/nature14236), [PPO 2017](https://arxiv.org/abs/1707.06347), [AlphaGo Zero 2017](https://doi.org/10.1038/nature24270), [MuZero 2019](https://arxiv.org/abs/1911.08265), [Sutton and Barto's book](http://incompleteideas.net/book/the-book-2nd.html).

Next: [How Models Are Trained Today](how-models-are-trained-today.md) shows how rewards came to language models, from the first human comparisons to the reasoning models of 2026.
