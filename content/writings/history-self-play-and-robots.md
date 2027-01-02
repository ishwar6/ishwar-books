---
title: "Its Own Teacher: Self-Play, Robots and the Bitter Lesson"
description: "How AlphaGo Zero and AlphaZero learned from nothing but the rules, how robots practise in thousands of made-up worlds, and what Richard Sutton thinks we should learn from it, from 2016 to 2026."
date: 2027-01-01
tags: [history, reinforcement-learning, deep-learning]
series: "How AI Got Here"
series_part: 21
motif: waves
accent: "#7cb7ff"
---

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

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="A circle of two boxes. The network gives first ideas to the search. The search looks ahead and gives a better move back. The network learns to say that move at once."><path class="sk-f1" d="M32 104L208 104Q220 104 220 116L220 188Q220 200 208 200L32 200Q20 200 20 188L20 116Q20 104 32 104Z"/><path class="sk-l1" d="M29.8 102.6 C69.1 105.5, 102.5 105.2, 206.3 102.6 M31.4 103.8 C92.5 105.9, 155.7 106, 207.9 103.2 M208 104 C215.1 102.6, 219.7 107.7, 220.5 117.7 M208.7 104.6 C218.4 103.5, 220.5 107.7, 220.7 118.2 M220 117.9 C220.8 140.1, 221.4 160.6, 219.6 190 M219.3 116.1 C218.7 135.8, 219.9 153.9, 220.4 188.9 M220 188 C218.6 195.7, 215.1 199.9, 206.7 202.2 M221.3 188.6 C218.9 194.7, 213.5 201, 205.7 197.7 M208.2 199.5 C144.8 202.1, 77.9 200.4, 34.2 201.3 M207 201 C165.8 199.3, 122.4 199.7, 33 199.8 M32 200 C25.6 201.8, 22 195.5, 18.3 186.6 M33.5 198.3 C24.5 202.1, 19 197.1, 22.3 189.2 M19.6 189.7 C22.1 162.4, 21.7 142.1, 20.4 117.3 M19.5 186.9 C19 160.6, 19.5 135, 20.3 116.6 M20 116 C20.7 109.7, 24.5 102.4, 33.3 102 M20.8 117.6 C21.5 107.3, 24.8 104.8, 33.6 105.7 M32 104 C32 104, 32 104, 32 104 M32 104 C32 104, 32 104, 32 104"/><text class="sk-t sk-b" x="120" y="146" font-size="20" text-anchor="middle">the network</text><text class="sk-t" x="120" y="171.6" font-size="20" text-anchor="middle">a first idea</text><path class="sk-f2" d="M392 104L568 104Q580 104 580 116L580 188Q580 200 568 200L392 200Q380 200 380 188L380 116Q380 104 392 104Z"/><path class="sk-l2" d="M392.9 105.9 C426.6 101.8, 464.1 102.7, 567.6 105.3 M391.8 103 C457.8 102.4, 522.2 104, 568.4 102.9 M568 104 C577.8 102.1, 580 106.7, 580.9 114.5 M567.8 104.4 C574.8 105.2, 578.8 108.7, 581.1 117.4 M580.3 114.1 C578.9 133.7, 580.2 150.9, 578 190 M580.3 116.3 C580.2 132.3, 579.5 146.8, 579 187.9 M580 188 C580.7 194, 574.6 202.1, 566.8 199.7 M581.1 186.5 C581.3 196.3, 575.7 200.1, 567.9 202 M566.6 200.4 C499.8 199.2, 430.4 201, 394.2 201.7 M568.6 201 C519.9 200.3, 469.6 199.8, 392 199.9 M392 200 C386.1 199.9, 382 193.9, 381.5 186.1 M390.3 198.4 C384.9 201.3, 379.9 196.9, 378.6 186.8 M378.6 186.5 C379.8 167.7, 380.5 145.1, 380.8 117.8 M380.2 187.5 C379.8 167.4, 379.1 147.8, 379.9 115.2 M380 116 C381.1 105.8, 385.6 103.1, 390.6 103.9 M381.2 116.9 C381.4 106.1, 383.1 102.4, 392 103.5 M392 104 C392 104, 392 104, 392 104 M392 104 C392 104, 392 104, 392 104"/><text class="sk-t sk-b" x="480" y="146" font-size="20" text-anchor="middle">the search</text><text class="sk-t" x="480" y="171.6" font-size="20" text-anchor="middle">looks ahead</text><path class="sk-l1 sk-thick" d="M149.8 95.9 C175 86.5, 250.4 40.6, 300.3 40.5 C350.2 40.5, 424.3 86.2, 449.3 95.5 M148.6 95 C173.8 85.4, 249.3 38.9, 299.7 39.2 C350.2 39.4, 426 87, 451.2 96.3"/><path class="sk-l1" d="M449.4 95.9 C446.9 96.4, 445 95.8, 436.3 95.9 M450.2 95.9 C447 95.4, 444.4 95.4, 436.7 95.4"/><path class="sk-l1" d="M450.6 95.5 C449 93.9, 448.5 91.6, 444.4 84.3 M450.3 96.4 C449.1 93.6, 447.9 90.7, 444.5 84.2"/><path class="sk-l2 sk-thick" d="M449.5 210.1 C424.7 219.5, 350.6 265.2, 300.7 265.1 C250.8 265.1, 175 218.8, 150 209.7 M450.9 209.4 C426.2 218.9, 350.6 265.7, 300.4 265.9 C250.1 266.1, 174.3 219.6, 149.4 210.5"/><path class="sk-l2" d="M149.7 210.2 C152.5 209.8, 155.5 210.9, 163.6 211.3 M149.8 209.8 C153.5 210.5, 156.9 210.2, 163.1 210.8"/><path class="sk-l2" d="M149.2 209.8 C151.6 211.7, 151.4 215.4, 154.9 221.7 M150 210.3 C151.2 213.7, 153.2 217.3, 155.7 221.7"/><text class="sk-t sk-c1 sk-b" x="300" y="34" font-size="20" text-anchor="middle">"try these moves first"</text><text class="sk-t sk-c2 sk-b" x="300" y="294" font-size="20" text-anchor="middle">"this one was really best"</text><text class="sk-t" x="300" y="158" font-size="20" text-anchor="middle">again and</text><text class="sk-t" x="300" y="184" font-size="20" text-anchor="middle">again</text></svg><figcaption>The network helps the search, and the search corrects the network. After many rounds both are strong.</figcaption></figure>

### How the search chooses

The search is a **Monte Carlo tree search** (MCTS). It grows a tree of possible futures, one path for each **simulation**. The rule below only says which move to *examine* next. The program later *plays* a move that was examined often.

> [!DEFINITION] Monte Carlo tree search (MCTS)
> A search that grows a tree of possible moves step by step. Each simulation walks down the tree, picking moves that look promising or are still unexplored. It scores the new position and passes the score back up the path. What is good for one player is bad for the other, so the sign changes at each move. The move with the most visits counts as the best.

$$
a = \arg\max_{a} \left[\, Q(s, a) + c_{\text{puct}}\, P(s, a)\, \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)} \,\right]
$$

$$Q(s, a)$$ is the average value found so far below move $$a$$, for the player who moves. $$P(s, a)$$ is the network's prior probability for the move. $$N(s, a)$$ counts how often the search has tried the move, and $$\sum_b N(s, b)$$ counts all visits to this position. The second term is an exploration bonus, like the bonus in the bandit rule. It is large for moves the network likes but the search has rarely tried, and $$c_{\text{puct}}$$ sets its weight.

Take three moves and $$c_{\text{puct}} = 1.5$$, with 12 visits so far. Move a has $$Q = 0.50$$, prior 0.6 and 10 visits, for a score of $$0.50 + 0.2834 = 0.7834$$. Move b has $$Q = 0.40$$, prior 0.3 and 2 visits, for $$0.40 + 0.5196 = 0.9196$$. Move c has prior 0.1, has never been tried ($$Q = 0$$) and scores 0.5196. The search tries move b next: its value is lower, but it is under-explored.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h5_scores"></div><figcaption>The three moves of the example as towers: blue is the value, orange the bonus. Each look goes to the tallest tower and makes its bonus smaller. Even move c gets one look in the end. Press "After 12 visits" for the numbers of the text.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 720 336" role="img" aria-label="The AlphaZero loop: the network guides a tree search, the search plays self-play games, and the visit counts and game results train the network."><text class="t-title" x="10" y="22">AlphaZero: search makes the targets, the network learns them</text><rect class="box-on" x="30" y="60" width="200" height="80" rx="6"/><text class="t-note" x="130" y="96" text-anchor="middle">network f(s)</text><text class="t-muted" x="130" y="113" text-anchor="middle">policy p and value v</text><rect class="box-3" x="300" y="60" width="190" height="80" rx="6"/><text class="t-note" x="395" y="87.5" text-anchor="middle">tree search (MCTS)</text><text class="t-muted" x="395" y="104.5" text-anchor="middle">800 simulations a move</text><text class="t-muted" x="395" y="121.5" text-anchor="middle">guided by p and v</text><rect class="box-2" x="550" y="60" width="150" height="80" rx="6"/><text class="t-note" x="625" y="87.5" text-anchor="middle">self-play game</text><text class="t-muted" x="625" y="104.5" text-anchor="middle">play the move</text><text class="t-muted" x="625" y="121.5" text-anchor="middle">the search likes</text><polyline class="edge" points="230,100 300,100"/><polygon class="arrow" points="300.0,100.0 292.0,104.0 292.0,96.0"/><polyline class="edge" points="490,100 550,100"/><polygon class="arrow" points="550.0,100.0 542.0,104.0 542.0,96.0"/><rect class="box" x="300" y="210" width="400" height="70" rx="6"/><text class="t-note" x="500" y="241" text-anchor="middle">training data for each position</text><text class="t-muted" x="500" y="258" text-anchor="middle">search visit counts π  and the final result z (win +1, draw 0, loss −1)</text><polyline class="edge-2" points="625,140 625,210"/><polygon class="arrow-2" points="625.0,210.0 621.0,202.0 629.0,202.0"/><polyline class="edge-on" points="300,245 130,245 130,140"/><polygon class="arrow-on" points="130.0,140.0 134.0,148.0 126.0,148.0"/><text class="t-note" x="30" y="275">train p toward π</text><text class="t-note" x="30" y="293">and v toward z</text><text class="t-muted" x="360" y="318" text-anchor="middle">The search is a better player than the raw network, so the network learns to copy a stronger player: itself, after thinking.</text></svg><figcaption>Policy improvement and policy evaluation, the two halves of Bellman's dynamic programming, here done by a search and a network. 800 simulations per move is the setting reported for AlphaZero.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 350" role="img" aria-label="Games lost against a perfect player. The network alone falls from 86 to 12 percent in 600 games against itself. With the search it goes from 28 percent up to 50, then down to 11."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="300.0" x2="530" y2="300.0"/><text class="t-tick" x="56.0" y="304.0" text-anchor="end">0</text><line class="grid" x1="64" y1="232.5" x2="530" y2="232.5"/><text class="t-tick" x="56.0" y="236.5" text-anchor="end">25</text><line class="grid" x1="64" y1="165.0" x2="530" y2="165.0"/><text class="t-tick" x="56.0" y="169.0" text-anchor="end">50</text><line class="grid" x1="64" y1="97.5" x2="530" y2="97.5"/><text class="t-tick" x="56.0" y="101.5" text-anchor="end">75</text><line class="grid" x1="64" y1="30.0" x2="530" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">100</text><text class="t-tick" x="64.0" y="320.0" text-anchor="middle">0</text><text class="t-tick" x="141.7" y="320.0" text-anchor="middle">100</text><text class="t-tick" x="219.3" y="320.0" text-anchor="middle">200</text><text class="t-tick" x="297.0" y="320.0" text-anchor="middle">300</text><text class="t-tick" x="374.7" y="320.0" text-anchor="middle">400</text><text class="t-tick" x="452.3" y="320.0" text-anchor="middle">500</text><text class="t-tick" x="530.0" y="320.0" text-anchor="middle">600</text><line class="axis" x1="64" y1="300" x2="530" y2="300"/><polyline class="l1" points="64.0,67.0 102.8,84.0 141.7,149.6 180.5,121.8 219.3,160.4 258.2,202.8 297.0,227.1 335.8,237.9 374.7,244.1 413.5,258.7 452.3,261.4 491.2,260.3 530.0,266.8"/><g class="mark"><title>network alone, 0: 86.3</title><circle class="s1 ring" cx="64.0" cy="67.0" r="5"/></g><g class="mark"><title>network alone, 50: 80</title><circle class="s1 ring" cx="102.8" cy="84.0" r="5"/></g><g class="mark"><title>network alone, 100: 55.7</title><circle class="s1 ring" cx="141.7" cy="149.6" r="5"/></g><g class="mark"><title>network alone, 150: 66</title><circle class="s1 ring" cx="180.5" cy="121.8" r="5"/></g><g class="mark"><title>network alone, 200: 51.7</title><circle class="s1 ring" cx="219.3" cy="160.4" r="5"/></g><g class="mark"><title>network alone, 250: 36</title><circle class="s1 ring" cx="258.2" cy="202.8" r="5"/></g><g class="mark"><title>network alone, 300: 27</title><circle class="s1 ring" cx="297.0" cy="227.1" r="5"/></g><g class="mark"><title>network alone, 350: 23</title><circle class="s1 ring" cx="335.8" cy="237.9" r="5"/></g><g class="mark"><title>network alone, 400: 20.7</title><circle class="s1 ring" cx="374.7" cy="244.1" r="5"/></g><g class="mark"><title>network alone, 450: 15.3</title><circle class="s1 ring" cx="413.5" cy="258.7" r="5"/></g><g class="mark"><title>network alone, 500: 14.3</title><circle class="s1 ring" cx="452.3" cy="261.4" r="5"/></g><g class="mark"><title>network alone, 550: 14.7</title><circle class="s1 ring" cx="491.2" cy="260.3" r="5"/></g><g class="mark"><title>network alone, 600: 12.3</title><circle class="s1 ring" cx="530.0" cy="266.8" r="5"/></g><polyline class="l2" points="64.0,225.2 102.8,165.8 141.7,186.6 180.5,231.7 219.3,240.6 258.2,251.4 297.0,278.4 335.8,286.5 374.7,265.7 413.5,281.1 452.3,279.2 491.2,281.9 530.0,269.5"/><g class="mark"><title>with the search, 0: 27.7</title><circle class="s2 ring" cx="64.0" cy="225.2" r="5"/></g><g class="mark"><title>with the search, 50: 49.7</title><circle class="s2 ring" cx="102.8" cy="165.8" r="5"/></g><g class="mark"><title>with the search, 100: 42</title><circle class="s2 ring" cx="141.7" cy="186.6" r="5"/></g><g class="mark"><title>with the search, 150: 25.3</title><circle class="s2 ring" cx="180.5" cy="231.7" r="5"/></g><g class="mark"><title>with the search, 200: 22</title><circle class="s2 ring" cx="219.3" cy="240.6" r="5"/></g><g class="mark"><title>with the search, 250: 18</title><circle class="s2 ring" cx="258.2" cy="251.4" r="5"/></g><g class="mark"><title>with the search, 300: 8</title><circle class="s2 ring" cx="297.0" cy="278.4" r="5"/></g><g class="mark"><title>with the search, 350: 5</title><circle class="s2 ring" cx="335.8" cy="286.5" r="5"/></g><g class="mark"><title>with the search, 400: 12.7</title><circle class="s2 ring" cx="374.7" cy="265.7" r="5"/></g><g class="mark"><title>with the search, 450: 7</title><circle class="s2 ring" cx="413.5" cy="281.1" r="5"/></g><g class="mark"><title>with the search, 500: 7.7</title><circle class="s2 ring" cx="452.3" cy="279.2" r="5"/></g><g class="mark"><title>with the search, 550: 6.7</title><circle class="s2 ring" cx="491.2" cy="281.9" r="5"/></g><g class="mark"><title>with the search, 600: 11.3</title><circle class="s2 ring" cx="530.0" cy="269.5" r="5"/></g><line class="grid" x1="536.0" y1="266.8" x2="546.0" y2="266.8"/><rect class="s1" x="550.0" y="261.8" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="270.8" text-anchor="start">network alone: 12.3</text><line class="grid" x1="536.0" y1="269.5" x2="546.0" y2="283.8"/><rect class="s2" x="550.0" y="278.8" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="287.8" text-anchor="start">with the search: 11.3</text><text class="t-tick" x="297.0" y="340.0" text-anchor="middle">games against itself</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">games lost, %</text></svg><figcaption>Average of three runs. The same network plays once without thinking and once with the search.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 360" role="img" aria-label="Six simulated worlds, each with one thing changed: ice, heavy, slow motor, big cube, light, sticky. One policy learns in all of them, and then it is put on the real robot."><path class="sk-f1" d="M26 52L108 52Q120 52 120 64L120 118Q120 130 108 130L26 130Q14 130 14 118L14 64Q14 52 26 52Z"/><path class="sk-l1" d="M23.8 50.6 C44.3 52.8, 58.9 52.5, 106.3 50.6 M25.4 51.8 C53.6 52.7, 84 52.7, 107.9 51.2 M108 52 C115.1 50.6, 119.7 55.7, 120.5 65.7 M108.7 52.6 C118.4 51.5, 120.5 55.7, 120.7 66.2 M120 65.9 C120.7 82.5, 121.3 97.5, 119.6 120 M119.3 64.1 C118.8 79, 120.1 92.2, 120.4 118.9 M120 118 C118.6 125.7, 115.1 129.9, 106.7 132.2 M121.3 118.6 C118.9 124.7, 113.5 131, 105.7 127.7 M108.2 129.5 C79.1 131.4, 46.6 129.6, 28.2 131.3 M107 131 C88.6 129.6, 67.9 130, 27 129.8 M26 130 C19.6 131.8, 16 125.5, 12.3 116.6 M27.5 128.3 C18.5 132.1, 13 127.1, 16.3 119.2 M13.6 119.7 C16.1 98.3, 15.7 84.1, 14.4 65.3 M13.5 116.9 C13.2 97.3, 13.7 78.3, 14.3 64.6 M14 64 C14.7 57.7, 18.5 50.4, 27.3 50 M14.8 65.6 C15.5 55.3, 18.8 52.8, 27.6 53.7 M26 52 C26 52, 26 52, 26 52 M26 52 C26 52, 26 52, 26 52"/><text class="sk-t" x="67" y="97.8" font-size="20" text-anchor="middle">icy</text><path class="sk-f4" d="M144 52L226 52Q238 52 238 64L238 118Q238 130 226 130L144 130Q132 130 132 118L132 64Q132 52 144 52Z"/><path class="sk-l4" d="M144.9 53.9 C159.8 50.6, 178.5 51.5, 225.6 53.3 M143.8 51 C175 51, 204.5 52.6, 226.4 50.9 M226 52 C235.8 50.1, 238 54.7, 238.9 62.5 M225.8 52.4 C232.8 53.2, 236.8 56.7, 239.1 65.4 M238.3 62.1 C236.7 77.4, 238 90.3, 236 120 M238.3 64.3 C238.2 76.3, 237.4 86.9, 237 117.9 M238 118 C238.7 124, 232.6 132.1, 224.8 129.7 M239.1 116.5 C239.3 126.3, 233.7 130.1, 225.9 132 M224.6 130.4 C194.4 129.5, 161.4 131.3, 146.2 131.7 M226.6 131 C204 130.5, 179.7 130, 144 129.9 M144 130 C138.1 129.9, 134 123.9, 133.5 116.1 M142.3 128.4 C136.9 131.3, 131.9 126.9, 130.6 116.8 M130.6 116.5 C131.9 103, 132.7 85.6, 132.8 65.8 M132.2 117.5 C131.9 102.5, 131.2 87.9, 131.9 63.2 M132 64 C133.1 53.8, 137.6 51.1, 142.6 51.9 M133.2 64.9 C133.4 54.1, 135.1 50.4, 144 51.5 M144 52 C144 52, 144 52, 144 52 M144 52 C144 52, 144 52, 144 52"/><text class="sk-t" x="185" y="97.8" font-size="20" text-anchor="middle">heavy</text><path class="sk-f2" d="M262 52L344 52Q356 52 356 64L356 118Q356 130 344 130L262 130Q250 130 250 118L250 64Q250 52 262 52Z"/><path class="sk-l2" d="M261.7 52.7 C279.6 50.5, 293.7 52.7, 344.9 51.5 M262.2 52.4 C294.1 51.4, 327.2 52.3, 344.9 52.9 M344 52 C352.1 54, 356.3 58.1, 357.3 63.7 M343 52.1 C352.2 49.9, 358.1 57.7, 357.6 64.7 M356.6 62.7 C357.1 83.1, 354.7 104.6, 356.8 120 M355 64.5 C356.1 84.5, 355.5 105.3, 355.9 116.9 M356 118 C354.3 126.8, 350.2 129.8, 342.9 131.6 M357 118.8 C354.6 127.9, 353.9 129.2, 346.1 131.3 M345.5 131.3 C326 129.9, 309.1 130.8, 264.2 127.8 M344 131 C319.3 129.2, 293.7 130.1, 261.1 130.1 M262 130 C252.3 128, 252 126.6, 250.4 120 M261.4 128.4 C255.4 130.5, 250.8 126.7, 250.1 119.5 M251.9 117.7 C247.7 103.2, 249.7 91.6, 251.2 61.9 M250.9 118.2 C250.5 96.9, 250.8 75.9, 249.5 64.1 M250 64 C251.5 54.4, 252.2 51.8, 262.4 53.8 M251.7 64.2 C251.2 58, 256.5 53.1, 260.4 54.2 M262 52 C262 52, 262 52, 262 52 M262 52 C262 52, 262 52, 262 52"/><text class="sk-t" x="303" y="97.8" font-size="20" text-anchor="middle">slow</text><path class="sk-f1" d="M26 148L108 148Q120 148 120 160L120 214Q120 226 108 226L26 226Q14 226 14 214L14 160Q14 148 26 148Z"/><path class="sk-l1" d="M24.4 147.6 C41.1 150.8, 59.2 149.8, 105.9 150.1 M26.6 147.6 C42.8 147.8, 60.9 148.1, 107.1 148.6 M108 148 C114.4 149.5, 120.6 153.1, 121.7 160.8 M106.1 147.9 C117.7 147.6, 120.4 149.7, 122 159.9 M120.9 159.2 C117.7 174, 120.4 193.4, 119.1 216 M120 160.6 C119.2 177.8, 121 195.9, 120.7 214.2 M120 214 C120.3 221.2, 118.1 228, 107 225 M120.9 212.7 C120.9 220.5, 115 224.2, 107.2 226.7 M107.9 228.1 C87.3 224, 69.9 224.1, 28.2 224.3 M107.3 227 C80.7 226.1, 51.5 226.1, 26.3 226.2 M26 226 C16.8 226.4, 15.9 221, 13.2 215.5 M26.6 224.5 C19.8 225.7, 15.8 222.5, 15.5 213.2 M14.9 214.8 C15.3 203.9, 14.1 189.2, 15.6 158.4 M13.4 214.8 C15.2 198.1, 14.3 181.5, 13 161 M14 160 C16 151, 17.2 148.5, 28.2 147.3 M16.1 159.5 C15.1 152.8, 18.8 146.7, 27.9 147.9 M26 148 C26 148, 26 148, 26 148 M26 148 C26 148, 26 148, 26 148"/><text class="sk-t" x="67" y="193.8" font-size="20" text-anchor="middle">big cube</text><path class="sk-f4" d="M144 148L226 148Q238 148 238 160L238 214Q238 226 226 226L144 226Q132 226 132 214L132 160Q132 148 144 148Z"/><path class="sk-l4" d="M145.6 146.5 C160.9 148.6, 178.8 148.8, 225.2 148.3 M145 149 C164.2 148.2, 183.6 147.9, 225.6 148.3 M226 148 C235.1 149, 238.8 152.1, 240 162 M227.7 147.7 C232 149.3, 236.6 150.7, 240.5 159.1 M239.2 159.8 C238.1 173.3, 237.2 186.2, 239.9 215.9 M239 160.8 C238.5 175.2, 238.3 190.5, 237.3 213.2 M238 214 C235.9 224, 235.7 225.8, 225.2 226.9 M238.7 215 C236.3 222.1, 235.1 228.4, 227.4 226 M224.4 224.6 C202.6 228.8, 184.8 227.9, 146.2 224.8 M226.9 227 C193.9 227, 163.3 226.1, 143.3 226.3 M144 226 C135.4 224.5, 133.9 223.7, 130 214.9 M145.7 224.6 C138.2 224.9, 129.7 222.3, 129.8 215.8 M131.9 216 C131.1 193.3, 131.1 173.6, 134 158.9 M132.2 213.2 C131.6 203.4, 131.8 191.1, 132.8 159.7 M132 160 C130 151.5, 136.2 149.2, 143.5 149.2 M130.1 158.8 C132.9 151.6, 135.1 149.3, 144.3 145.7 M144 148 C144 148, 144 148, 144 148 M144 148 C144 148, 144 148, 144 148"/><text class="sk-t" x="185" y="193.8" font-size="20" text-anchor="middle">light</text><path class="sk-f2" d="M262 148L344 148Q356 148 356 160L356 214Q356 226 344 226L262 226Q250 226 250 214L250 160Q250 148 262 148Z"/><path class="sk-l2" d="M262.3 149.7 C276.4 148.6, 294 150, 344.5 146.6 M261.1 148.2 C283.3 148.6, 304.1 147.7, 344 148 M344 148 C351.4 148.5, 357.1 151.1, 354 158.8 M344.8 147.4 C351.5 146, 358 151.8, 353.9 158.3 M357.5 160.4 C354.1 179, 353.9 200.5, 356.3 215.9 M355.8 161 C356.4 172.5, 356.4 185.1, 356.2 214.4 M356 214 C355.9 222.4, 353.2 228, 343.3 224.4 M356.6 212.9 C356.6 223.7, 350.3 227.4, 342.5 225.3 M345.2 225.5 C322.2 226.9, 299.6 225.2, 264.2 225.3 M344.3 226.9 C325.7 225.7, 307.9 226.1, 262.6 226.4 M262 226 C253.9 226.9, 251.9 222.1, 251.2 214.4 M260.5 224.6 C251.6 224.1, 248.6 222.1, 249.2 213.5 M248.9 212.8 C251.3 193.6, 248.1 175.2, 247.9 159.4 M250.9 213.9 C248.9 197.8, 250 179.1, 250.4 160.5 M250 160 C248.4 152.1, 255.3 149.9, 263.3 146.7 M248.6 158 C250.8 150.4, 256.5 146.9, 260.7 148.4 M262 148 C262 148, 262 148, 262 148 M262 148 C262 148, 262 148, 262 148"/><text class="sk-t" x="303" y="193.8" font-size="20" text-anchor="middle">sticky</text><text class="sk-t sk-b" x="190" y="32" font-size="20" text-anchor="middle">made-up worlds, all different</text><path class="sk-l0 sk-thick" d="M375.1 136.6 C385.4 134.6, 396 137.3, 425.9 137.2 M375.5 135.4 C389 136.9, 401.7 135.3, 424.5 135.8"/><path class="sk-l0" d="M423.2 135.8 C422.3 136.7, 418.8 139.4, 412.4 142.5 M424 136.3 C420.3 138.1, 417.4 140.1, 413.2 142.5"/><path class="sk-l0" d="M424.3 135.4 C421.5 135.1, 419.4 132.5, 412.9 130 M424.1 136 C420.6 134, 416.6 131.6, 412.6 129"/><path class="sk-f3" d="M442 96L574 96Q586 96 586 108L586 164Q586 176 574 176L442 176Q430 176 430 164L430 108Q430 96 442 96Z"/><path class="sk-l3" d="M441.7 97.6 C469.4 96.2, 496 93.7, 575.4 96.3 M442.7 95.2 C487.1 96.2, 532.6 97.2, 573.7 94.9 M574 96 C583.4 94.4, 583.8 99.5, 585.6 107.1 M575.9 94.5 C582.1 95.9, 586.1 98.9, 585.7 108.3 M584.3 106.3 C584.9 122.4, 587.6 137.9, 584.2 165.8 M585.4 107.5 C584.5 121.2, 585.2 134.2, 585.1 164.9 M586 164 C585.1 170.3, 581.4 177.9, 573.8 177.5 M586.1 163.3 C586 170.1, 583.9 173.7, 576.3 177.5 M573.4 174.6 C522.4 178.6, 474.9 177.8, 444.1 177.3 M574.1 176.9 C527.5 177.4, 479.9 176.5, 440.9 177 M442 176 C436.1 178, 431.8 169.9, 430.9 162.4 M440.7 174.9 C433.3 176.1, 432.3 171.3, 429.8 164.2 M429.3 163.2 C428.3 141.8, 429.8 121.5, 429.4 109.4 M429.3 164.2 C429.3 144.1, 430.2 122.9, 430.9 107.6 M430 108 C430 97.9, 434.9 96.4, 441.5 97.9 M430.3 107.6 C430.2 98.8, 434.8 95.4, 444.5 97.4 M442 96 C442 96, 442 96, 442 96 M442 96 C442 96, 442 96, 442 96"/><text class="sk-t sk-b" x="508" y="130" font-size="20" text-anchor="middle">one policy</text><text class="sk-t" x="508" y="155.6" font-size="20" text-anchor="middle">for all</text><path class="sk-l3 sk-thick" d="M506.4 184.4 C506.3 195.8, 506.2 206.5, 506.4 242.5 M509.1 184.5 C507.5 205.6, 507.5 227.7, 508.1 244.9"/><path class="sk-l3" d="M508.6 243.7 C506.7 241.4, 505.3 239.1, 501.2 233.3 M507.7 243.9 C505.7 239.6, 503 235.2, 501.5 233.1"/><path class="sk-l3" d="M508.1 243.3 C510.1 241, 511.2 239.2, 515.1 232.6 M507.9 243.6 C509.5 241.5, 510.6 239.7, 515.1 233"/><path class="sk-fbad" d="M442 250L574 250Q586 250 586 262L586 318Q586 330 574 330L442 330Q430 330 430 318L430 262Q430 250 442 250Z"/><path class="sk-lbad" d="M441.1 251.4 C468 253, 493.5 251, 571.9 252 M442 250.3 C471.7 249.8, 502.7 250.5, 573.3 250.1 M574 250 C581 250.8, 584.9 254, 587.1 261.5 M572.5 252 C582.8 251.7, 584.2 251.9, 587.5 264.3 M585.6 262.7 C584.3 282.2, 585.4 306.6, 586.5 319.7 M585 262.2 C586.2 275.5, 587.7 290.5, 586.3 317.2 M586 318 C584.3 326.6, 584 331.9, 574.3 330.3 M585.5 317.6 C585.4 325.5, 582.5 329, 574.9 328.8 M576 332.1 C537.6 329.9, 501.3 330, 444.1 328.9 M573.8 330.8 C536.5 330.9, 496.3 330.7, 441.5 329.3 M442 330 C433.8 328.6, 431.7 326.2, 430.6 318.7 M440.9 329.2 C435 332, 431 324.5, 430.4 318.8 M429.7 317.5 C429.7 305.9, 431.6 291.3, 431 261 M430 318.5 C430.5 295.2, 428.8 274.1, 429.1 262.9 M430 262 C431.7 254.1, 434.6 248.8, 444.1 250.8 M432 263.1 C429.7 253.1, 433.1 249.9, 443.2 252.4 M442 250 C442 250, 442 250, 442 250 M442 250 C442 250, 442 250, 442 250"/><text class="sk-t sk-b" x="508" y="284" font-size="20" text-anchor="middle">the real</text><text class="sk-t sk-b" x="508" y="309.6" font-size="20" text-anchor="middle">robot</text><text class="sk-t" x="206" y="296" font-size="20" text-anchor="middle">the real world is</text><text class="sk-t" x="206" y="322" font-size="20" text-anchor="middle">only one more</text></svg><figcaption>Each simulated world is a little wrong in its own way. The real one is somewhere in the middle of the crowd.</figcaption></figure>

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
