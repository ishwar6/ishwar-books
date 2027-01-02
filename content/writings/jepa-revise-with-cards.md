---
title: "JEPA Cards: Remember the Section Without Notes"
description: "Questions from every page of the JEPA section that come back when you miss them, a simple schedule, and the numbers worth knowing on one page."
date: 2027-01-02
tags: [jepa, world-models, self-supervised-learning]
series: "JEPA, From the Ground Up"
motif: graph
accent: "#4fd1a1"
series_part: 40
---

Cover the next line with your hand. Which one loss falls to zero while the model learns nothing?

Agreement alone. If you knew it, you will meet it again in some days. If not, you will meet it tomorrow. That is the whole trick of this page.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g9_deck"></div><figcaption>A card that you knew comes back after 1, 3, 7 and then 21 days. A card that you missed comes back in the same round, and again tomorrow. Your progress stays in this browser only.</figcaption></figure>

## How to use the deck

1. Say the answer aloud, or write one line. Do this **before** you look. A thought like "yes, I know that one" does not count.
2. Be strict. If the reason was wrong, the card was missed, even if the number was right.
3. Stop after ten minutes. Short rounds on many days beat one long evening.

When you miss a card, open the page that it names and go to its map. Most often one branch is enough. If a formula is the problem, do its sum again with the [four balls](jepa-the-maths-of-learning.md) or the [cart](jepa-the-maths-of-acting.md).

## A schedule

| When | What | Minutes |
|---|---|---|
| Today | the cards of one or two stages | 10 |
| Tomorrow | the cards that come back, then one more stage | 10 |
| After one week | [the map](jepa-revise-on-one-map.md), then the cards | 30 |
| After three weeks | the map without its notes, and one formula chain | 30 |
| Before a talk | the map, and the table below | 15 |

## The numbers worth knowing

You do not need many. These carry an argument, and each one has its conditions on its page.

| Number | What it says | Page |
|---|---|---|
| 66.9 against 40.7 | embeddings against pixels as the target, I-JEPA, 1% of the labels | [1](jepa-predict-the-meaning.md) |
| 1992 | the idea and the collapse are both this old | [4](jepa-where-it-came-from.md) |
| 25, 25, 1 | the weights of VICReg: agree, spread, no copies | [9](jepa-vicreg.md) |
| 0.996 | the slow copy of I-JEPA at the start. It walks 249 steps behind | [14](jepa-i-jepa.md) |
| 0.05 | the one weight λ of LeJEPA | [13](jepa-lejepa-tested.md) |
| 0.41 × N, and 1.06 | SIGReg for a collapsed batch, and for a fair sample | [12](jepa-sigreg.md) |
| 79.3% | I-JEPA on ImageNet, frozen, with a linear probe | [15](jepa-i-jepa-results.md) |
| 48.7% | our small I-JEPA, linear probe after ten epochs. Raw pixels give 41.1% | [16](jepa-train-your-own.md) |
| 52% | hide 90% of a film one by one: so many hidden tokens still show in another frame | [17](jepa-v-jepa.md) |
| 77.3% | V-JEPA 2 on motion (SSv2) | [18](jepa-v-jepa-2.md) |
| 98%, then 99.8% | a physics test, and a detector without physics | [20](jepa-intuitive-physics.md) |
| 62 hours, 16 seconds | robot films for V-JEPA 2-AC, and its time for one move | [24](jepa-robots.md) |
| 84% and 14% | LeWorldModel in two rooms, an outside test: near goals, and far goals | [25](jepa-leworldmodel.md) |
| 27%, then 73% | our planner with a straight ruler, and with one along the cloud | [27](jepa-good-prediction-bad-plan.md) |
| 18.0%, then 73.3% | one level of planning against three, AntMaze | [28](jepa-hierarchy.md) |
| 24 and 25 | forecasts that JEPA made better, and worse | [31](jepa-other-data.md) |
| 97.2% | what V-JEPA 2.1 keeps when films are damaged. With stretching included: 87.2% | [32](jepa-why-it-is-good.md) |

If you keep only one line, keep this one: **a low loss proves nothing by itself.** Look at the cloud, use a probe, and compare with something that has not learned.

## One last test

Explain JEPA to a friend in three sentences. One says what is hidden, one says what is predicted, and one says what can go wrong. If your friend asks "and why does it not just cheat?", you explained it well.

That was the last of the forty pages. The next step is not a page: [download a small model](jepa-start-here.md), and ask it a question of your own.
