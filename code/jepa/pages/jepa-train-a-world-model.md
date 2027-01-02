---
title: "Train a JEPA World Model Yourself, in One Minute"
description: "Build a small JEPA world model from zero in one file, watch it collapse with an almost perfect loss, repair it with one extra term, and plan with it."
date: 2027-01-02
tags: [jepa, world-models, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 7
motif: code
accent: "#4fd1a1"
---

Here are two world models that we trained. The first has a prediction error of 0.00000004. The second has an error of 0.015, which is more than 300,000 times larger. Now both must steer an agent to a goal. The first reaches **5%** of its goals. The second reaches **100%**.

If you judge by the loss, you keep the wrong one. This page builds both models from zero, so you can see why. The program is [g7_grid.py](https://github.com/ishwar6/ishwar-books/tree/main/code/jepa), about 140 lines and a small helper file. It needs only PyTorch. All runs of the grid take a minute or two on a laptop, without a GPU and without a download.

Then we take the same idea to real pictures: an agent in two rooms, seen only as pixels.

> [!TIP] The whole idea in one minute
> - The world is a grid of 8 × 8 squares. The model gets 64 names and never sees a coordinate.
> - It learns one point for every square and one arrow for every move. Point plus arrow should land on the point of the next square.
> - With the prediction loss alone, all points slide into **one lump**. The error goes to zero, and the map is gone.
> - One extra term keeps the cloud of points spread out. Then the points unfold into a flat sheet: **a map that nobody gave to the model**.
> - To act, the agent tries the four moves in its head and takes the one that lands nearest to the goal.

## The world: 64 names and four moves

An agent stands on one square of a grid. It can go right, left, up or down. At a wall it stays where it is.

The model must not get the map for free. So each square has only a name, a number from 0 to 63. The model does not know that square 9 lies next to square 10. It could just as well be 64 towns with random names. All it gets is a list of experiences: I was in A, I did this, I came to B.

```python
xy    = torch.tensor([(x, y) for y in range(8) for x in range(8)])  # for the world and the pictures only
moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]                          # right, left, up, down
step  = torch.stack([((xy + torch.tensor(m)).clamp(0, 7) @ torch.tensor([1, 8])) for m in moves], 1)
here  = torch.arange(64).repeat_interleave(4)                       # I was in A
move  = torch.arange(4).repeat(64)                                  # I did this
there = step[here, move]                                            # I came to B
```

With 64 squares and 4 moves there are 256 experiences. In 32 of them the agent runs into a wall, so A and B are the same square. Keep these 32 in mind. They decide the whole story.

{{SK:g7_grid_model|The whole model. Every square has a point, every move has an arrow, and point plus arrow should land on the next point.}}

## The model: 136 numbers

A JEPA has an [encoder and a predictor](jepa-world-models.md). Ours are as small as they can be.

- The **encoder** is a table. It gives each square $$x$$ a point $$s_x = f_\theta(x)$$ with two numbers.
- The **predictor** adds an arrow. For the move $$a$$ it has an arrow $$u_a$$ of two numbers, and its guess is $$\hat s_y = s_x + u_a$$.

That is 64 × 2 + 4 × 2 = 136 numbers to learn. The prediction loss is the squared distance between the guess and the real next point, averaged over the 256 experiences and the two coordinates:

$$
\mathcal L_{\text{pred}} = \frac{1}{256 \cdot 2} \sum_{(x,\,a,\,y)} \lVert s_x + u_a - s_y \rVert^2
$$

Here $$x$$ is the square before the move, $$a$$ the move, and $$y$$ the square after it. In code it is two lines:

```python
guess = point[here] + arrow[move]
error = ((guess - point[there])**2).mean()
```

Notice that the target `point[there]` comes from the same table, and the gradient flows into it. There is no slow copy and no blocked gradient.

## Run 1: the prediction loss alone

We start all points at random near the middle and do 800 updates with Adam and a learning rate of 0.03. The numbers are the mean of ten runs with different seeds. A trip is one pair of start and goal, and there are 64 × 63 = 4,032 of them. The agent has 14 steps, which is exactly enough from corner to corner.

| | Loss | Spread of the cloud | Trips that arrive |
|---|---|---|---|
| Prediction alone | 0.00000004 | 0.0001 | **4.8%** |
| A random walk | | | 11.8% |
| The true map | | | 100% |

The spread is the standard deviation of the points in the widest direction of the cloud. It fell from 0.1 to 0.0001. All 64 squares now sit in practically one place, and all arrows have almost no length. The guess "I will be at the same point" is then always right.

The agent is even worse than a random walk, and there is a simple reason. Its choice is fixed: on the same square, for the same goal, it always does the same. So when it returns to a square, it goes round in a circle for ever. A random walk at least gets out again.

{{SCENE:jp_g7_fold|The 64 squares of the world above, and their points in the embedding space below. Without the extra term the points fall into one lump. With it they open into a flat sheet. We drew the net between neighbours. The model never sees it. Real points of our run with seed 0.}}

## Why does the loss want a lump?

It is not bad luck. You can work it out by hand.

Look at one direction only, and take a perfect map: eight columns with equal spaces between them, scaled so that the spread is 1. The space between two columns is then $$u = 1/\sqrt{5.25} = 0.436$$, because the eight numbers 0 to 7 have the variance $$(8^2-1)/12 = 5.25$$.

Now choose the arrow for "right". For 56 of the 64 squares the right answer is 0.436. For the 8 squares at the right wall the answer is 0, because the agent does not move. One arrow cannot do both. The best compromise is the average, 7/8 of the space. What stays is an error that this map cannot avoid:

$$
\mathcal L_{\text{pred}} = \frac12 \cdot \frac78 \cdot \frac18 \cdot u^2 = 0.0547 \times 0.1905 = 0.0104
$$

The factor 1/2 is there because we average over two coordinates, and a step to the right changes only one.

Now shrink the whole map to half its size, the points and the arrows together. Every gap halves, so every squared error is divided by 4. The loss falls from 0.0104 to 0.0026, and the map is not better at all. Shrink it again, and the loss falls again. **The loss pays for a smaller map, and the end of this road is a lump.**

The walls prove that only a lump is perfect. For a loss of zero, point plus arrow must hit the next point every time. At the right wall the next point is the same point, so the arrow for "right" must be zero. The other three walls do the same to the other three arrows. But with arrows of zero, every square must have the same point as its neighbour, and so all 64 points are one.

In a real world model the walls have other names. They are noise, hidden objects, anything that the predictor cannot know. Wherever an error remains, shrinking the embedding makes it cheaper.

## Run 2: one extra term

We add [SIGReg](jepa-sigreg.md) with the weight $$\lambda = 0.1$$. It looks at the cloud from 16 random directions and checks that each shadow looks like a bell curve with spread 1.

$$
\mathcal L = \mathcal L_{\text{pred}} + \lambda \,\text{SIGReg}(S)
$$

$$S$$ is the table of all 64 points. The code is short:

```python
t    = torch.linspace(0, 3, 17)                       # 17 frequencies
bell = torch.exp(-t**2 / 2)                           # the bell curve, seen through these frequencies

area = torch.full((17,), 3 / 16); area[[0, -1]] /= 2  # 16 steps between 17 points, the two ends count half
area = 2 * area * bell                                # twice, for the negative side, and weighted by the bell

def sigreg(points, slices=16):
    side   = torch.randn(points.shape[1], slices); side = side / side.norm(dim=0)
    shadow = (points @ side)[..., None] * t
    return (((shadow.cos().mean(0) - bell)**2 + shadow.sin().mean(0)**2) @ area).mean() * len(points)
```

`area` turns the sum over the 17 frequencies into an integral. Here are the same ten seeds:

| | Loss | Spread | Position can be read | Trips that arrive |
|---|---|---|---|---|
| Prediction alone | 0.00000004 | 0.0001 | 0.03 | 4.8% |
| Prediction + SIGReg | 0.015 | 0.95 | **0.99** | **100%** in all ten runs |
| The same, with the names mixed up | 1.6 | 0.95 | 0.03 | 5.8% |

"Position can be read" is a linear [probe](jepa-i-jepa.md): how much of the true row and column can a straight-line fit get out of the two numbers? It is 1 if the fit is perfect, and 0 if it is no better than always naming the middle of the grid. Nobody told the model about rows and columns. It found them, because a flat sheet is the best way to make four arrows work for 64 squares.

The last row is a control. We take the good points and give them to the wrong squares. The cloud has the same shape and the same spread, and the agent fails. The prediction error jumps to 1.6. So a round cloud alone is worth nothing. Prediction gives the order, and the extra term gives the room.

Is our sum from above right? With a small weight, $$\lambda = 0.01$$, the cloud has a spread of 0.90 and 0.89 in its two directions. The squares of the two have the mean 0.80, so the formula says 0.0104 × 0.80 = 0.0083. The run gives **0.0084**. With a larger weight the grid is less even, and the formula no longer fits.

## How the agent uses its map

The planner is the smallest possible one. It looks one step ahead:

```python
imagined = point[:, None] + arrow                                   # where do the four moves land?
best = ((imagined[:, :, None] - point)**2).sum(-1).argmin(1)        # the move that lands nearest to the goal
```

It does this move in the real world, looks where it is, and plans again. On this grid, one step is enough. There is no wall in the middle, and the map is almost an even grid. So the move that lands nearest to the goal also brings the agent closer on foot. The next page shows what happens when that is not true.

## The strange part: a lump can still steer

When we planned this page, we expected a clean story: collapse, and the agent is lost. The runs are less tidy. Look what happens if we stop the training without SIGReg earlier:

{{FIG:g7_grid_time|Trips that arrive, in %, after different numbers of updates. Orange: the prediction loss alone. Green: with SIGReg. Mean of ten seeds. The bands go from the worst seed to the best. After 50, each step to the right doubles the updates.}}

After 200 updates the cloud without SIGReg has shrunk to a spread of 0.004. Still the agent reaches 68% of its goals on average, and three of the ten seeds reach all of them.

The reason is in the planner. It asks which of four points is **nearest** to the goal. If you shrink a map to the size of a stamp, the nearest town stays the nearest town. So a small map steers as well as a large one, as long as its shape is right. The prediction loss does order the points on the way down.

Then why is it lost at 800? Our reading: the map becomes smaller than the small trembling of the optimiser, and its shape drowns. The rounding of the computer is only a part of it. With 64-bit numbers the mean rises from 5% to 14%, because one seed of ten keeps its map. With a smaller learning rate, 0.01 in place of 0.03, the lump is still ordered at 800 updates, and the agent reaches 66%.

{{SK:g7_grid_why|Three states of the same map. Shrinking does not hurt the planner. Losing the shape does.}}

SIGReg is not faster. After 200 updates it reaches 58%, less than the 68% without it. But then it climbs to 100% at 800 updates, and at 1,600 it is still there.

We also tried two sizes of the start and two learning rates, always with 800 updates. Prediction alone gives means from 5% to 68%, and SIGReg gives 84% to 100%. That is the honest claim: the extra term does not add knowledge. It makes the result **hold still**.

It has a price as well. With $$\lambda = 0.2$$ the success falls to 87%, and with 0.5 to 67%. Our guess: SIGReg wants a bell curve from every side, and a square grid must bend to look like one.

> [!PAPER] Zhang et al. (2026), H-JEPA · appendix · page 20
> [![The sentence that calls a prediction loss near zero the signature of collapse](/img/jepa/papers/g7-hjepa-zero.png)](/img/jepa/papers/g7-hjepa-zero.png)
>
> **What it says:** "A prediction loss falling toward zero is the signature of collapse, since constant embeddings are trivially predictable."
>
> **What it means:** in most of machine learning a loss near zero is good news. Here it is an alarm. In a healthy run the authors often see the prediction loss **rise** first, while the cloud spreads out, and then settle above zero. So log two numbers from the first day: the loss, and the spread of the embeddings.

## The next step: real pictures

A table works for 64 squares. A camera gives a new picture each time, so now the encoder must be a network. Our second program is `g7_rooms.py`. The world has two rooms and one door, and the model sees only a picture of 64 × 64 pixels with the dot and the wall.

| Part | In the grid | In the two rooms |
|---|---|---|
| Encoder | a table, 64 × 2 | four convolution layers, then 32 numbers |
| Predictor | add an arrow | a small network that adds a change to the embedding |
| Experiences | 256, all of them | aimless walks, new ones in every batch |
| Prediction | 1 step | 4 steps in the head, without looking again |
| Extra term | SIGReg, 16 directions | SIGReg, 256 directions |
| Planner | tries 4 moves | [CEM](jepa-planning.md), 300 plans of 10 steps, 10 rounds |

The training loop is the same idea with one new part. The model makes four steps in a row, each from its own last guess, so it learns to dream several steps. (LeWorldModel trains with one step.)

```python
z = enc(render(s).flatten(0, 1)).view(128, 5, 32)     # 128 films with 5 pictures each
guess, error = z[:, 0], 0
for i in range(4):
    guess = pred(guess, a[:, i])          # goes on from its own guess
    error = error + (guess - z[:, i + 1]).pow(2).mean() / 4
loss = error + 0.1 * sum(sigreg(z[:, i]) for i in range(5)) / 5
```

We trained it for 800 updates with three seeds. Then it had to make 100 trips per seed inside one room. Each trip starts more than 12 pixels from the goal. It counts if the agent comes within 3 pixels, in at most 40 actions of up to 3 pixels.

| | Prediction alone | With SIGReg |
|---|---|---|
| Prediction loss | **0.00046** | 0.024 |
| Spread, mean of the 32 numbers | 0.014 | 0.967 |
| Position read by a small network, typical (RMS) error | 7.00 px | **0.37 px** |
| The same after 10 steps in the head, mean error | 18.6 px | **3.0 px** |
| Trips that arrive, inside one room | 16% | 27% |

The first four rows repeat the story of the grid. The model with the lower loss is the collapsed one. In ten steps of an aimless walk the agent moves 13.8 pixels on average, and this model is wrong by 18.6. Somebody who knew the start and said "it did not move" would do better. The model with SIGReg is wrong by only 3.0 pixels, after ten steps that it only imagined.

The last row breaks the story. The good model knows where it is, and it predicts well. Still it reaches only 27% of the goals in its own room, where no wall stands in the way. A random walk reaches 11%.

## Build your own: a short checklist

1. **Start with a world that you can check.** You need the true position to know if the embedding has it.
2. **Log the spread next to the loss.** If both fall, it is an alarm. Then look at the next point of this list.
3. **Train a probe.** It tells you if the position can still be read.
4. **Add two baselines:** a random agent, and an agent with the true world. Without them, a success rate has no meaning.
5. **Use several seeds.** Our ten runs without SIGReg at 200 updates go from 15% to 100%. With one seed you could have told any story.
6. **Then plan, and count the trips.** A good loss and a good probe do not promise a good agent.

## Summary

- A JEPA world model can be as small as 136 numbers: a point for every square and an arrow for every move.
- With the prediction loss alone, the loss falls to 0.00000004, the cloud becomes a lump, and the agent reaches 4.8% of its goals.
- The loss itself wants the lump: half the map size divides every remaining error by four.
- With SIGReg, all ten runs reach 100%, and a linear probe reads the position with 0.99.
- A shrunken map can still steer while its shape is right. So prediction alone gives 5% to 68%, depending on the moment you stop.
- A round cloud with the wrong order is useless. Prediction gives the order, and the extra term gives the room.

On the grid, a good map was enough. In two rooms it is not, and that is the next page: [good prediction, bad plan](jepa-good-prediction-bad-plan.md).

## References

- Our code and results: [g7_grid.py and g7_rooms.py](https://github.com/ishwar6/ishwar-books/tree/main/code/jepa).
- L. Maes et al., [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312), March 2026: the two loss terms that both programs copy.
- W. Zhang, B. Terver, M. Rabbat, Y. LeCun, R. Balestriero, [H-JEPA](https://arxiv.org/abs/2610.06805), October 2026, page 20.
- R. Balestriero, Y. LeCun, [LeJEPA](https://arxiv.org/abs/2511.08544), November 2025: where SIGReg comes from.
