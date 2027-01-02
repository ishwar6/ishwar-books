---
title: "H-JEPA: A Long Trip Needs More Than One Clock"
description: "Why one world model cannot plan a long trip, how a hierarchy of JEPAs splits the work, the trained H-JEPA of October 2026, and what is still missing."
date: 2027-01-02
tags: [jepa, world-models, robotics]
series: "JEPA, From the Ground Up"
group: 7
motif: timeline
accent: "#4fd1a1"
---

An agent can make four moves. It wants to plan 16 steps ahead. How many plans are there? 4 × 4 × 4, sixteen times: **4,294,967,296**.

Now let it first choose where to be after every four steps, and then find the way to each of these places. That leaves **391,649** plans to check. The trip is the same, and there is 10,966 times less to think about.

People do this all the time. You do not plan a trip to Paris as a list of muscle movements. Yann LeCun uses this example in his talks.

From an office in New York, the first plan has two parts: go to the airport, catch a plane. "Go to the airport" becomes a goal for a smaller plan: go down to the street, find a taxi. Only at the very bottom are there muscles.

LeCun drew a machine for this in 2022 and called it **H-JEPA**, the hierarchical JEPA. For four years it was mostly a drawing. In October 2026 a team with LeCun trained one, end to end, from pixels. This page shows the idea, the two systems that lead to it, and what is still a drawing.

> [!TIP] The whole idea in one minute
> - One world model with a short step is precise, and it cannot look far. The number of plans explodes, and small errors add up.
> - So stack several. The upper model takes **long steps** and keeps **few details**. The lower model takes short steps and keeps many.
> - The upper model plans first. Its first imagined state becomes the **sub-goal** of the model below.
> - In 2026 this works in simulation: on a maze with a four-legged robot, success goes from 18% with one level to 73% with three.
> - On a real robot, a simpler version with two levels in one shared space worked. The full H-JEPA was not tested in a closed loop on one.

## Count the plans

Let us do the count slowly, because it is the reason for everything else. The agent lives on an open grid and can go right, left, up or down.

**Flat.** Every step has 4 choices. For 16 steps that makes

$$
4^{16} = 4{,}294{,}967{,}296
$$

**Two levels.** The upper level thinks in jumps of four steps. Where can you be after exactly four steps? On 25 places.

(Turn the grid by 45 degrees. Now each step changes both coordinates by plus or minus one. So each has 5 possible values after four steps, and 5 × 5 = 25.) Four jumps make $$25^4 = 390{,}625$$ upper plans. Then the lower level finds the way for each of the four jumps, with $$4^4 = 256$$ short plans each:

$$
25^4 + 4 \cdot 4^4 = 390{,}625 + 1{,}024 = 391{,}649
$$

{{SK:g7_h_count|The same 16 steps, searched in one piece and in two levels.}}

There are two gains here. The jumps multiply less often: 4 times and not 16 times. And the lower plans are **added** and not multiplied, because each leg of the trip is solved alone.

A real planner does not list all plans. It [tries some of them](jepa-planning.md) and improves the best. But the same explosion hurts it: with a fixed number of tries, a longer horizon is covered more and more thinly. And the count hides a promise. Somebody must know which jumps are possible, and that the places between are good places to stop. That somebody is the upper world model.

On a real grid there is an easier trick: remember the places that you have already reached. After 16 steps there are only 17 × 17 = 289 of them. But in the embedding space of a learned model, two plans almost never end on exactly the same point, so this trick fails there.

## Two clocks, two amounts of detail

Time is only half of the idea. The other half is what each level remembers.

To predict the next tenth of a second of a walking robot, you need the angle of every joint. To predict where it will be in one minute, the angles are useless. Nobody can say in which position the left knee will be. The room can be predicted, and the knee cannot.

So a level with a long step **should** forget the knee. If it is trained to predict, and free to choose its own embedding, then it can drop what it cannot predict. This is the main idea of [JEPA](jepa-predict-the-meaning.md), applied once more on top of itself.

> [!PAPER] Dawid and LeCun (2023), lecture notes · Figure 11 · page 22
> [![Two JEPAs stacked: the lower one predicts over a short time, the upper one over a longer time](/img/jepa/papers/g7-lecun-hjepa.png)](/img/jepa/papers/g7-lecun-hjepa.png)
>
> **What it says:** a lower JEPA-1 makes "short-time predictions based on many details", and a higher JEPA-2 "makes predictions for the longer term based on fewer details".
>
> **What it means:** follow the left column from the bottom to the top. The picture $$x_0$$ goes through one encoder and becomes an embedding. This embedding is the input of a **second** encoder, which makes a shorter summary. Each level has its own predictor and its own distance $$D$$. The lower one compares its guess with a picture that comes soon, $$x_1$$. The upper one compares with a picture that comes later, $$x_2$$.
>
> The circles $$z$$ and $$z'$$ are [latent variables](jepa-energy-and-probability.md), for everything that cannot be known from the past. Keep them in mind for the end of the page.

These lecture notes are an open description of the idea. They draw the architecture, and they report no trained model. In LeCun's slides of January 2024, the trained version is still future work, on "toy planning problems".

{{SCENE:jp_g7_floors|An example trip of 80 steps with three clocks. The top floor plans the whole trip in 4 long steps. Its first point falls one floor down and becomes the goal there, and so on to the ground. The robot has 8 motors, and a jump of an upper floor is described by 4 numbers.}}

## Step one: two clocks in one space (HWM)

In April 2026 Wancong Zhang, Basile Terver and their colleagues published hierarchical planning with world models, **HWM**. They kept it simple. Both levels use the **same** embedding space, the one of an existing world model such as V-JEPA 2. Only the clock differs.

The new part is the long step. A jump covers many small actions, and a list of many actions is a large thing to search. So a small network squeezes the list into a **macro-action**, just 4 numbers on the real robot. The upper predictor learns what happens after such a macro-action.

{{SK:g7_h_macro|A long step. Many small actions become 4 numbers, and the upper predictor jumps over all of them at once.}}

> [!PAPER] Zhang et al. (2026), HWM, v3 · Table 1 · page 6
> [![Success rates on a real Franka arm with and without the hierarchy](/img/jepa/papers/g7-hwm-table.png)](/img/jepa/papers/g7-hwm-table.png)
>
> **What it says:** on a real Franka arm, "evaluated end-to-end from a single goal image", the flat planner puts the cup and the box in place in 0% of the trials. With the hierarchy it is 70% and 60%. For the drawer it goes from 30% to 70%.
>
> **What it means:** the lower model has the same architecture and the same training data in both rows, so the gain comes from the second level. To pick something up and put it elsewhere, the hand must first move **away** from the look of the final picture. A planner with a short view never does that. A sub-goal in the middle makes the detour visible.

The cup and the box each had 10 pairs of start and goal, with five tries for each pair. The five tries nearly always end the same way, so 70% means about 7 pairs of 10. This is the strongest result on a real robot that we know for a JEPA planner with more than one level. But the two levels share one space, so the upper level cannot forget the knee. It is not yet the machine of the drawing.

## Step two: the trained H-JEPA

**H-JEPA**, by Wancong Zhang, Basile Terver, Michael Rabbat, Yann LeCun and Randall Balestriero, appeared in October 2026. We read version 2. Here each level has its own embedding space, and all levels are trained together, from pixels, with no pretrained part.

### The architecture

Level 1 is a [LeWorldModel](jepa-leworldmodel.md). Every further level sits on top of the one below. We write a small number in brackets for the level, so $$s^{(2)}_t$$ is an embedding of level 2 at its own time step $$t$$. (The paper writes $$z$$ for these embeddings.)

$$
s^{(\ell)}_t = f^{(\ell)}\big(s^{(\ell-1)}_{2t}\big), \qquad
u^{(\ell)}_t = A^{(\ell)}\big(u^{(\ell-1)}_{2t},\; u^{(\ell-1)}_{2t+1}\big)
$$

- $$\ell$$ is the level, and $$f^{(\ell)}$$ is its encoder. It looks at every second embedding of the level below. Above level 1 it is a small network with two layers.
- $$u^{(\ell)}_t$$ is the action at this level, and $$A^{(\ell)}$$ squeezes two actions of the level below into one. So a macro-action of level 2 covers two steps of level 1, and it has only 4 numbers.
- The 2 is the **stride** that we use here for the formula. The paper allows other strides, and its analysis of costs uses 3.

Let us put in real times. One step of level 1 is 5 steps of the simulator. With a stride of 2, one step of level 2 is 10, and one step of level 3 is 20.

### The loss

$$
\mathcal L^{(\ell)} = \mathcal L^{(\ell)}_{\text{pred}} + \lambda_\ell\, \text{SIGReg}\big(S^{(\ell)}\big)
$$

Every level has the two terms that you know. $$\mathcal L^{(\ell)}_{\text{pred}}$$ is the error of the predictor of this level: past states and actions go in, the next state comes out. $$S^{(\ell)}$$ is the cloud of all embeddings of this level, and $$\lambda_\ell$$ is the weight of its [anti-collapse term](jepa-sigreg.md). The losses are added.

> [!PAPER] Zhang et al. (2026), H-JEPA, v2 · Figure 2 · page 3
> [![Level 2 encodes every other state of level 1, and each level has its own prediction loss and SIGReg](/img/jepa/papers/g7-hjepa-train.png)](/img/jepa/papers/g7-hjepa-train.png)
>
> **What it says:** "All levels are trained end-to-end, with gradients from upper-level objectives propagating through lower-level encoders."
>
> **What it means:** in panel (a), look at the pale columns. Level 1 uses them, and level 2 skips them. That is the slower clock. In panel (b), each level has a complete small JEPA of its own.
>
> The sentence about the gradients is the difference to a tower that is built floor by floor. The upper floor can ask the lower one to keep something that only matters in the long run. Each floor also needs its own SIGReg. Without it, a lazy upper floor could make everything equal, and its prediction would be perfect.

### Planning from the top down

The picture now and the goal picture are encoded at every level. The top level, number $$L$$, searches macro-actions so that its last imagined state lands near the goal. Its cost $$E$$ is the distance that you know:

$$
E^{(L)} = \big\lVert \hat s^{(L)}_H - s^{(L)}_g \big\rVert^2
$$

Then it gives its first imagined state, $$\hat s^{(2)}_1$$ in a model with two levels, to the level below as a sub-goal. But the two levels have different spaces. How can level 1 measure a distance to a point of level 2? It sends its own guess **up** through the encoder of level 2, and compares there:

$$
E^{(1)} = \big\lVert f^{(2)}\big(\hat s^{(1)}_2\big) - \hat s^{(2)}_1 \big\rVert^2
$$

The lower index 2 is the stride: two steps of level 1 are one step of level 2. So the lower floor must match only what the upper floor has kept. The sub-goal says where the robot should be, and it can leave the knee open.

HWM searches with samples. H-JEPA follows the gradient: it starts from several random plans and improves each in up to 90 small steps. After 10 steps of the simulator, everything is planned again.

On the maze, the flat planner looks 23 steps ahead. Each step has 5 actions of 8 numbers, so it must find 23 × 40 = **920 numbers** at once. The top floor of the three-level model plans 5 steps with 4 numbers each. That is **20 numbers** for almost the same time, 100 steps of the simulator against 115. The two lower floors look only two steps ahead at first. They add 8 and 80 numbers, so the first plan has **108** in all.

## What came out

In AntMaze, a robot with four legs must walk through a maze. The model sees 64 × 64 pixels and the 27 numbers of the robot's own body sensors.

{{FIG:g7_h_depth|Visual AntMaze: success in % with one to four levels, three seeds. Green: the full hierarchy. Blue: the same model planned flat on level 1, with the best of the distances that its upper levels offer. From Table 1 and page 8 of the paper.}}

Three levels are four times as good as one: 73.3% against 18.0%. Two levels lie between them, at 39.3%. With a fourth level it is 63.3%, and the error bars (± 3.5 and ± 7.7) are too wide to call this a real drop.

> [!PAPER] Zhang et al. (2026), H-JEPA, v2 · Table 1 and Figure 7 · page 7
> [![A table in which only the distance changes, and three maps of the maze coloured by distance to one point](/img/jepa/papers/g7-hjepa-table1.png)](/img/jepa/papers/g7-hjepa-table1.png)
>
> **What it says:** for the first rows, only the space in which the goal distance is measured was changed. In every model, at least one higher space gives better plans than the "native" space of level 1.
>
> **What it means:** look at the three mazes on the right. On level 1, everything is red: every place is "far" from the star, so the planner has no slope to follow. On level 3 the colour changes smoothly along the corridors. The upper level has learned something like walking distance, and nobody asked for it.
>
> In the model with three levels, the better ruler alone lifts the flat planner from 16.7% to 22.0%. The whole hierarchy reaches 73.3%.

The comparison with HWM is the fairest test, because both use the same code and the same data. HWM cuts the trip into the same pieces and keeps one space. On AntMaze the three-level H-JEPA has nearly twice its success. So neither the ruler nor the cutting explains the 73% alone.

On the cube task it is better by less. On FourRoom and Push-T the two are similar. So separate spaces help **sometimes**, and a second clock helps more often.

Do the upper levels really forget the knee? The authors test it with probes. In AntMaze and with a walking humanoid, the state of the body fades on level 2, and the position stays. In FourRoom, what fades is a second dot that sometimes jumps at random, so nobody could predict it. In the tasks with a robot hand there is little of this.

## Limits

- **Simulation.** All success rates of H-JEPA come from a simulator with a fixed camera. For real robot films from the DROID data set, the authors only compare the planned path with the path of a human, on 16 clips. An arm that stays still gets 0%, and the human path 100%. H-JEPA gets 40%, HWM 35% and the flat model 34%. No robot moved, and the authors name that as the next step.
- **It can collapse in a new way.** On DROID the scene changes from film to film. The model then kept the scene and dropped the arm, and its score was zero. It needed a third loss term that guesses the action from two states ([inverse dynamics](jepa-good-prediction-bad-plan.md)).
- **Depth costs data.** Each level needs longer films. On Push-T, four levels can use only 14% of the training steps, and the result gets worse.
- **Slow plans.** A preprint of November 2026, WARP-JEPA, timed the three-level model on AntMaze. One episode took about 84 seconds on a large GPU, nearly all of it for search. With small networks that propose plans, it was more than 13 times faster.
- **Fixed clocks.** The stride is a number that a person chooses. Real sub-tasks do not all take the same time.
- **Hierarchy is no cure by itself.** Another paper of 2026, Hi-LeWM, put a second level on a frozen LeWorldModel. By itself this did not help. The search had to stay near long actions that occur in the training data.

## Is the plan of 2022 done?

| Part of the plan | State at the end of 2026 |
|---|---|
| Several levels, trained together from pixels | Done in simulation, two to four levels |
| Upper levels drop details on their own | Seen in the mazes and the humanoid, little in robot-hand tasks |
| Plans from the top, sub-goals for the floor below | Done in simulation. On a real arm only with one shared space (HWM) |
| A latent variable $$z$$ for what cannot be known | Not in H-JEPA: it makes one guess for each action |
| Steps of different length, chosen by the model | Open. The stride is fixed |
| Learn from films without actions | Open. Every level is trained with actions |
| Learned costs, a memory, a part that sets the goals | Open. The goal is still a picture from a person |

So the drawing has its first working copy, and it is small. Its two boldest lines, the hidden variable and the learning from plain films, are not in it. [LeCun's plan](jepa-lecuns-plan.md) has the full list of parts.

## Summary

- A flat search over 16 steps with 4 moves has 4,294,967,296 plans. Two levels with jumps of four have 391,649.
- A hierarchy uses a slow clock with few details on top, and a fast clock with many details below.
- HWM (April 2026) has two clocks in one shared space. On a real arm it went from 0% to 70% for the cup and 60% for the box.
- H-JEPA (October 2026) trains up to four levels together, each with its own space, prediction loss and SIGReg.
- On AntMaze the authors report 18.0% with one level, 73.3% with three and 63.3% with four.
- The upper spaces also give a better sense of distance. Alone it helps a flat planner a little. Together with the sub-goals it helps a lot.
- Still open: a closed loop on a real robot, the latent variable, learned step lengths, and films without actions.

So much for agents that act. The next group leaves the robots and goes to other data, first [pictures with words](jepa-vision-and-language.md).

## References

- A. Dawid, Y. LeCun, [Introduction to Latent Variable Energy-Based Models](https://arxiv.org/abs/2306.02572), 2023, Figure 11.
- W. Zhang et al., [Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208), April 2026, version 3.
- W. Zhang, B. Terver, M. Rabbat, Y. LeCun, R. Balestriero, [H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning](https://arxiv.org/abs/2610.06805), October 2026, version 2.
- N. Caselli et al., [Mind the Gap: Promises and Pitfalls of Hierarchical Planning in LeWorldModel](https://arxiv.org/abs/2607.12547), July 2026 (Hi-LeWM).
- J. Li et al., [WARP-JEPA](https://arxiv.org/abs/2611.10806), November 2026, preprint, Table S7.
- Y. LeCun, [Objective-Driven AI](https://www.ece.uw.edu/wp-content/uploads/2024/01/lecun-20240124-uw-lyttle.pdf), slides of a lecture, January 2024, slide 76.
