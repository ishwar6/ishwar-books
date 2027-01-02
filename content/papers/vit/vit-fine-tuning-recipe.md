---
title: "The Fine-tuning Recipe, and a Run of Our Own"
description: "SGD with momentum, averaged weights, cosine decay and clipping, each with small numbers. Then 300 steps on a laptop that take a ViT from 10.0% to 99.7% on ten easy classes."
part: 3.4
covers: "§4.1 (Fine-tuning), Table 4, Appendix B.1.1"
date: 2026-10-17
tags: [vit, vision-transformer, fine-tuning, transfer-learning, computer-vision]
---

We gave a pre-trained Vision Transformer (ViT) a new, empty last layer for ten classes. After 5 small steps it named 983 of 1,000 test pictures correctly. Before the first step it was at 10.0%, pure chance. How can so little training do so much?

The long work was done before, in pre-training. Fine-tuning only has to point a trained model at a new question. This page reads the paper's recipe for it, works through each part with small numbers, and then runs it.

## Fine-tuning: SGD with momentum, cosine decay, clipping {§4.1}

> [!PAPER] · §4.1, Training and Fine-tuning
> [![For fine-tuning we use SGD with momentum, batch size 512, for all models, see Appendix B.1.1. For ImageNet results in Table 2, we fine-tuned at higher resolution: 512 for ViT-L/16 and 518 for ViT-H/14, and also used Polyak and Juditsky (1992) averaging with a factor of 0.9999](/img/papers/vit/p3-finetune-recipe.png)](/img/papers/vit/p3-finetune-recipe.png)
>
> **What it says:** "For fine-tuning we use SGD with momentum, batch size 512, for all models". For the ImageNet results of Table 2, the models are fine-tuned at "512 for ViT-L/16 and 518 for ViT-H/14", with "Polyak & Juditsky (1992) averaging with a factor of 0.9999".
>
> **What it means:**
>
> Pre-training and fine-tuning use different optimizers. Adam is good at finding its way from a random start. Fine-tuning starts from a good place and only needs small, steady steps, and plain SGD with momentum does that with less memory.
>
> The two odd resolutions follow from the patch sizes. 512 is $$32 \times 16$$, so ViT-L/16 gets a 32 × 32 grid of 1,024 patches. 518 is $$37 \times 14$$, so ViT-H/14 gets 37 × 37 = 1,369 patches. Both are chosen to divide evenly by the patch. Polyak averaging, defined below, is the last polish for the headline numbers.

> [!DEFINITION] SGD with momentum
> Stochastic gradient descent: step against the gradient of the current batch. **Momentum** keeps a running "velocity" that adds up past gradients, like a ball rolling downhill. It smooths out the noise of single batches and speeds up travel along steady slopes.

> [!DEFINITION] Polyak averaging
> Keeping a running average of the weights during training and using the average, not the last weights, at the end. The last weights jitter from step to step; their average sits in the middle of the jitter. A factor of 0.9999 means each step moves the average by 0.0001 of the way to the current weights.

### Momentum and averaging, by hand

For one weight $$w$$ with the gradient $$g_t$$ at step $$t$$:

$$
u_t = \mu\,u_{t-1} + g_t, \qquad w_t = w_{t-1} - \eta\,u_t, \qquad \bar w_t = \beta\,\bar w_{t-1} + (1 - \beta)\,w_t
$$

| Sign | Meaning |
|---|---|
| $$u_t$$ | the velocity: past gradients added up, with 10% forgotten at each step |
| $$\mu$$ | the momentum, 0.9: how much of the old velocity stays |
| $$\eta$$ | the learning rate |
| $$\bar w_t$$ | the running average of the weight (Polyak averaging) |
| $$\beta$$ | how slowly the average moves. The paper uses 0.9999 |

With a steady gradient $$g$$, the velocity grows towards $$g\,(1 + 0.9 + 0.81 + \dots) = g/(1 - 0.9) = 10g$$. So with a steady gradient, the steps become up to ten times longer than without momentum. Gradients that change their sign mostly cancel.

Here are the gradients 0.5, −0.1 and 0.3 with $$\eta = 0.01$$, and an average of five weights with $$\beta = 0.9$$:

```text
  SGD momentum 0.9, lr 0.01, t=1: g= 0.50  velocity = 0.9*velocity + g = 0.5000  w = w - lr*velocity = 0.99500
  SGD momentum 0.9, lr 0.01, t=2: g=-0.10  velocity = 0.9*velocity + g = 0.3500  w = w - lr*velocity = 0.99150
  SGD momentum 0.9, lr 0.01, t=3: g= 0.30  velocity = 0.9*velocity + g = 0.6150  w = w - lr*velocity = 0.98535
  torch.optim.SGD(momentum=0.9) after the same gradients: w=0.98535  (ours 0.98535)
  Polyak (exponential) averaging, factor 0.9: weights [1.0, 1.2, 0.9, 1.1, 1.05] -> averages [1.0, 1.02, 1.008, 1.0172, 1.0205]
  a factor of 0.9999 averages over roughly the last 1/(1 - 0.9999) = 10,000 steps
```

At step 2 the gradient is −0.1, which asks the weight to go up. But the velocity is still $$0.9 \times 0.5 - 0.1 = 0.35$$, so the weight goes on down. One weak push does not turn the direction. A strong one can: a gradient of −0.6 would give $$0.45 - 0.6 = -0.15$$. The average in the lower lines is calm too: the weights jump between 0.9 and 1.2, and it moves only from 1.0 to 1.0205.

### Table 4: short runs

> [!PAPER] · Table 4
> [![Table 4, hyperparameters for fine-tuning: ImageNet 20 000 steps, base LR in 0.003, 0.01, 0.03, 0.06; CIFAR100 and CIFAR10 10 000 steps, base LR in 0.001, 0.003, 0.01, 0.03; Oxford-IIIT Pets and Oxford Flowers-102 500 steps, same range; VTAB (19 tasks) 2 500 steps, 0.01. Caption: all models are fine-tuned with cosine learning rate decay, a batch size of 512, no weight decay, and grad clipping at global norm 1. If not mentioned otherwise, fine-tuning resolution is 384](/img/papers/vit/p3-table4.png)](/img/papers/vit/p3-table4.png)
>
> **What it says:** ImageNet is fine-tuned for 20,000 steps, CIFAR for 10,000, Pets and Flowers for 500, each VTAB task for 2,500 at a learning rate of 0.01. All runs use "cosine learning rate decay, a batch size of 512, no weight decay, and grad clipping at global norm 1". The usual "fine-tuning resolution is 384".
>
> **What it means:**
>
> Fine-tuning is short. Pre-training ViT-B/16 on JFT took about 518,000 steps of 4,096 pictures; fine-tuning on Pets takes 500 steps of 512. The body already knows how to see. Fine-tuning only points it at a new question.
>
> "No weight decay" is a deliberate change from pre-training. Weight decay pulls weights towards zero, and in fine-tuning that means pulling them away from the pre-trained values that make the model good. Clipping, the last item, guards against single bad steps.

> [!DEFINITION] Gradient clipping at global norm 1
> Before each step, measure the length of the whole gradient, all weights together, as one long vector. If it is longer than 1, shrink every number by the same factor so the length becomes 1. The direction stays; only an unusually large step is cut down.

**Cosine decay.** With the start value $$\eta_0$$ and $$T$$ steps in all, step $$t$$ gets:

$$
\eta_t = \eta_0 \cdot \tfrac{1}{2}\left(1 + \cos\frac{\pi t}{T}\right)
$$

The cosine runs from 1 to −1 while $$t$$ runs from 0 to $$T$$. Adding 1 and halving turns this into a smooth slope from 1 to 0. For ImageNet with $$\eta_0 = 0.03$$ and $$T = 20{,}000$$, step 10,000 gets 0.015 and step 15,000 gets 0.0044.

**Clipping.** The length of the whole gradient is $$\lVert g \rVert = \sqrt{\sum_i g_i^2}$$. The gradient is divided by $$\max(1,\ \lVert g \rVert)$$. So a short gradient stays as it is, and a long one is cut to length 1:

```text
  clipping at global norm 1: gradients of two tensors [3, 0] and [4]; global norm sqrt(9 + 0 + 16) = 5.0 > 1, so every gradient is multiplied by 1/5: [0.6, 0.0] and [0.8]; direction kept, length 1
  torch.nn.utils.clip_grad_norm_: [0.6, 0.0] and [0.8]
```

The length is $$\sqrt{9 + 16} = 5$$, so every number is divided by 5. The direction stays the same.

Here is Table 4 in passes over the data:

```text
  fine-tuning ImageNet           : 20,000 steps x batch 512 =  10.24M pictures seen =     8.0 passes over 1,280,000 training pictures
  fine-tuning CIFAR-100          : 10,000 steps x batch 512 =   5.12M pictures seen =   102.4 passes over 50,000 training pictures
  fine-tuning CIFAR-10           : 10,000 steps x batch 512 =   5.12M pictures seen =   102.4 passes over 50,000 training pictures
  fine-tuning Oxford-IIIT Pets   :    500 steps x batch 512 =   0.26M pictures seen =    69.6 passes over 3,680 training pictures
  fine-tuning Oxford Flowers-102 :    500 steps x batch 512 =   0.26M pictures seen =   125.5 passes over 2,040 training pictures
  fine-tuning VTAB task          :  2,500 steps x batch 512 =   1.28M pictures seen =  1280.0 passes over 1,000 training pictures
  ImageNet fine-tuning at base LR 0.03, cosine: step 0 -> 0.03, step 10,000 -> 0.015, step 15,000 -> 0.0044, step 20,000 -> 0
```

Pets is seen about 70 times, and a VTAB task with 1,000 pictures 1,280 times. For Flowers we count the training and the validation pictures together. With the 1,020 training pictures alone it would be 251 passes. Small tasks get many passes but few steps.

### How the settings were chosen

> [!PAPER] · Appendix B.1.1
> [![Appendix B.1.1, Fine-tuning: we fine-tune all ViT models using SGD with a momentum of 0.9. We run a small grid search over learning rates, see learning rate ranges in Table 4. To do so, we use small sub-splits from the training set (10% for Pets and Flowers, 2% for CIFAR, 1% ImageNet) as development set and train on the remaining data. For final results we train on the entire training set and evaluate on the respective test data. For fine-tuning ResNets and hybrid models we use the exact same setup, with the only exception of ImageNet where we add another value 0.06 to the learning rate sweep](/img/papers/vit/p3-b11-sweep.png)](/img/papers/vit/p3-b11-sweep.png)
>
> **What it says:** "SGD with a momentum of 0.9", and "a small grid search over learning rates". To choose, they hold out "10% for Pets and Flowers, 2% for CIFAR, 1% ImageNet" of the training set as a development set. "For final results we train on the entire training set". ResNets and hybrids get the same setup, plus a learning rate of 0.06 on ImageNet.
>
> **What it means:**
>
> A few learning rates are tried for each task, and the winner is chosen on held-out training pictures, never on the test set. Picking on the test set would be like a student who sees the exam before choosing how to study.
>
> After the choice, the held-out pictures go back in, and the final model trains on everything. The table lists 0.06 for ImageNet, and this text explains it: only ResNets and hybrids get that extra try.

> [!DEFINITION] Development set and grid search
> A **development set** (or validation set) is a slice of the training data kept aside to choose settings. A **grid search** tries every value in a short list, here four learning rates, and keeps the one that does best on the development set.

> [!PAPER] · Appendix B.1.1
> [![Appendix B.1.1 continued: for ResNets we also run the setup of Kolesnikov et al. (2020) and select the best results across this run and our sweep. Finally, if not mentioned otherwise, all fine-tuning experiments run at 384 resolution (running fine-tuning at different resolution than training is common practice (Kolesnikov et al., 2020))](/img/papers/vit/p3-b11-res.png)](/img/papers/vit/p3-b11-res.png)
>
> **What it says:** ResNets get BiT's own fine-tuning setup as well, and "the best results across this run and our sweep" count. "All fine-tuning experiments run at 384 resolution", which "is common practice".
>
> **What it means:**
>
> The baseline gets two chances: the paper's recipe and its own original recipe, whichever is better. This is how a careful paper protects itself from the charge "you tuned your model and not the opponent".
>
> The 384 rule ties back to Section 3.2. Unless the paper says otherwise, every ViT fine-tuning number comes from a model whose position table was stretched first. For a /16 model, that is 14 × 14 to 24 × 24.

> [!PAPER] · Appendix B.1.1
> [![Appendix B.1.1, VTAB: for VTAB we follow the protocol in Kolesnikov et al. (2020), and use the same hyperparameter setting for all tasks. We use a learning rate of 0.01 and train for 2500 steps. We chose this setting by running a small sweep over two learning rates and two schedules, and selecting the setting with the highest VTAB score on the 200-example validation sets. We follow the pre-processing used in Kolesnikov et al. (2020), except that we do not use task-specific input resolutions. Instead we find that Vision Transformer benefits most from a high resolution (384 by 384) for all tasks](/img/papers/vit/p3-b11-vtab.png)](/img/papers/vit/p3-b11-vtab.png)
>
> **What it says:** VTAB uses "the same hyperparameter setting for all tasks": "a learning rate of 0.01 and train for 2500 steps", chosen on "200-example validation sets". Unlike BiT, no task-specific picture sizes: ViT "benefits most from a high resolution (384 × 384) for all tasks".
>
> **What it means:**
>
> On VTAB, tuning each of 19 tasks separately would be both costly and unfair, since each task has only 1,000 pictures. So one setting serves all 19, chosen once on small validation slices of 200 pictures.
>
> The last sentence is a finding, not only a setting. BiT picks the picture size task by task. ViT does best at 384 on every task, so it needs no such rule.

### Our fine-tuning run

The paper's runs are too large for one computer: 20,000 steps of 512 pictures at 384 pixels. We keep the parts of the recipe and make everything smaller. We start from ViT-B/16 with its ImageNet-21k weights and [a new head of zeros](part-3-fine-tuning-and-setup.md).

The task is **Imagenette**, ten easy ImageNet classes such as tench (a fish), church, golf ball and parachute. It has 9,469 training and 3,925 validation pictures, stored at 160 pixels.

[`vit_part3_finetune.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_finetune.py) runs 300 steps of 32 pictures at 224 pixels. That is 9,600 pictures, about one pass. Four choices are ours. The batch has 32 pictures, the warm-up 30 steps, and the learning rate is 0.003 without a search. The weights are averaged with a factor of 0.99, because the run is so short.

```python
opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=0.0)
for step in range(1, STEPS + 1):
    for g in opt.param_groups:
        g['lr'] = lr_at(step - 1)                               # warm-up, then cosine to 0
    loss = F.cross_entropy(model(pixel_values=x).logits, y)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # global norm 1
    opt.step()
    for pe, pm in zip(ema.parameters(), model.parameters()):   # Polyak average, factor 0.99
        pe.mul_(0.99).add_(pm.detach(), alpha=0.01)
```

```text
== 2. fine-tuning: 300 steps, batch 32, SGD momentum 0.9, no weight decay, base LR 0.003, linear warm-up 30 steps, cosine decay to 0, clip at global norm 1.0, weight average factor 0.99, random horizontal flips ==
  step   0: validation accuracy (1,000 pictures, 100 per class) 10.0%  (zero head: every class ties, the first wins)
  step   5: lr 0.00040  loss 2.3014  gradient norm before clipping   1.151  validation  98.3%   [39 s]
  step  10: lr 0.00090  loss 2.2914  gradient norm before clipping   1.197  validation  99.0%   [76 s]
  step  25: lr 0.00240  loss 2.1605  gradient norm before clipping   1.123  validation  99.0%   [137 s]
  step  50: lr 0.00296  loss 1.6761  gradient norm before clipping   1.280  validation  99.1%   [220 s]
  step 100: lr 0.00254  loss 0.9975  gradient norm before clipping   1.655  validation  99.4%   [359 s]
  step 150: lr 0.00178  loss 0.6214  gradient norm before clipping   1.523  validation  99.6%   [494 s]
  step 200: lr 0.00092  loss 0.4379  gradient norm before clipping   1.217  validation  99.7%   [599 s]
  step 250: lr 0.00026  loss 0.4833  gradient norm before clipping   1.825  validation  99.7%   [718 s]
  step 300: lr 0.00000  loss 0.3019  gradient norm before clipping   1.104  validation  99.7%   [850 s]
  clipping was active in 292 of 300 steps; median gradient norm: first 50 steps 1.197, last 50 steps 1.393
  mean training loss: steps 1 to 10 2.299, steps 291 to 300 0.350; pictures seen 9,600 = 1.01 passes over the training set
```

Read the loss and the accuracy side by side. After 5 steps the accuracy jumps from 10.0% to 98.3%. The loss has hardly moved from $$\ln 10 = 2.3026$$: it is 2.3014.

How can both be true? Accuracy asks only which class has the highest score. The loss asks how sure the model is of the right class.

Suppose the right class gets 0.101 and each of the other nine about 0.0999. The answer is right, but the loss is $$-\ln 0.101 = 2.293$$, still close to the start. With 0.9 for the right class, the answer is the same and the loss is only 0.105.

(The two numbers in our log also come from different pictures: the loss from the training batch, the accuracy from test pictures.)

<figure class="fig"><svg viewBox="0 0 800 310" role="img" aria-label="Left: the training loss of each step of our fine-tuning run, falling from ln 10 towards zero, with the learning-rate schedule dashed. Right: validation accuracy on 1,000 Imagenette pictures at a few steps, rising from 10 percent to near 100 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Fine-tuning ViT-B/16 on Imagenette: 300 steps of 32 pictures</text><text class="t-note" x="70.0" y="46.0" text-anchor="start">training loss per step (and learning rate, dashed)</text><line class="grid" x1="70" y1="256.0" x2="370" y2="256.0"/><text class="t-tick" x="64.0" y="260.0" text-anchor="end">0.0</text><line class="grid" x1="70" y1="156.0" x2="370" y2="156.0"/><text class="t-tick" x="64.0" y="160.0" text-anchor="end">1.2</text><line class="grid" x1="70" y1="56.0" x2="370" y2="56.0"/><text class="t-tick" x="64.0" y="60.0" text-anchor="end">2.3</text><polyline class="l1" points="71.0,56.0 72.0,56.0 73.0,56.0 74.0,56.0 75.0,56.1 76.0,56.2 77.0,56.3 78.0,56.5 79.0,56.7 80.0,57.0 81.0,57.3 82.0,57.8 83.0,58.2 84.0,58.7 85.0,59.5 86.0,59.6 87.0,60.4 88.0,61.9 89.0,62.5 90.0,63.3 91.0,64.4 92.0,65.3 93.0,66.6 94.0,66.9 95.0,68.3 96.0,70.8 97.0,71.1 98.0,74.0 99.0,74.5 100.0,75.9 101.0,77.4 102.0,78.2 103.0,81.2 104.0,82.6 105.0,80.9 106.0,85.9 107.0,86.4 108.0,91.6 109.0,89.6 110.0,94.3 111.0,93.5 112.0,97.0 113.0,95.3 114.0,96.3 115.0,103.4 116.0,100.2 117.0,101.3 118.0,101.9 119.0,102.3 120.0,110.4 121.0,109.9 122.0,108.3 123.0,110.4 124.0,114.1 125.0,112.4 126.0,120.9 127.0,119.2 128.0,124.6 129.0,125.8 130.0,126.8 131.0,124.3 132.0,125.6 133.0,124.7 134.0,128.6 135.0,128.9 136.0,127.2 137.0,135.9 138.0,135.9 139.0,143.4 140.0,143.4 141.0,140.5 142.0,140.6 143.0,153.9 144.0,138.3 145.0,147.3 146.0,139.2 147.0,143.9 148.0,146.2 149.0,151.3 150.0,149.5 151.0,147.7 152.0,152.1 153.0,152.4 154.0,149.3 155.0,163.3 156.0,160.4 157.0,155.8 158.0,162.5 159.0,166.5 160.0,160.5 161.0,164.6 162.0,164.6 163.0,162.2 164.0,169.6 165.0,160.9 166.0,170.1 167.0,172.4 168.0,180.3 169.0,161.4 170.0,169.4 171.0,168.4 172.0,180.9 173.0,176.2 174.0,175.5 175.0,172.6 176.0,172.8 177.0,177.3 178.0,180.8 179.0,178.2 180.0,187.1 181.0,181.4 182.0,179.3 183.0,190.7 184.0,184.0 185.0,178.6 186.0,181.6 187.0,191.6 188.0,188.8 189.0,191.7 190.0,191.7 191.0,193.1 192.0,192.4 193.0,189.4 194.0,195.8 195.0,194.4 196.0,191.3 197.0,189.6 198.0,200.2 199.0,194.6 200.0,197.0 201.0,193.1 202.0,193.0 203.0,199.2 204.0,198.8 205.0,202.7 206.0,193.1 207.0,200.7 208.0,194.5 209.0,212.2 210.0,192.8 211.0,202.4 212.0,201.6 213.0,203.6 214.0,205.4 215.0,193.9 216.0,202.6 217.0,207.4 218.0,207.3 219.0,200.4 220.0,202.0 221.0,197.4 222.0,212.3 223.0,207.5 224.0,209.0 225.0,202.6 226.0,209.4 227.0,216.7 228.0,211.6 229.0,203.6 230.0,205.9 231.0,212.0 232.0,206.7 233.0,214.5 234.0,205.5 235.0,201.2 236.0,213.8 237.0,204.7 238.0,206.5 239.0,214.0 240.0,214.0 241.0,218.8 242.0,207.1 243.0,218.2 244.0,212.8 245.0,220.7 246.0,209.3 247.0,214.0 248.0,219.9 249.0,201.3 250.0,218.5 251.0,209.9 252.0,220.9 253.0,215.1 254.0,218.0 255.0,213.2 256.0,213.9 257.0,221.1 258.0,217.2 259.0,218.1 260.0,221.2 261.0,216.2 262.0,215.6 263.0,218.5 264.0,216.9 265.0,221.7 266.0,222.1 267.0,219.4 268.0,223.4 269.0,221.6 270.0,218.0 271.0,212.3 272.0,221.2 273.0,222.9 274.0,222.7 275.0,218.0 276.0,219.8 277.0,221.0 278.0,225.8 279.0,223.5 280.0,223.9 281.0,223.1 282.0,218.7 283.0,220.6 284.0,211.9 285.0,223.5 286.0,226.3 287.0,226.5 288.0,227.5 289.0,216.1 290.0,217.6 291.0,223.4 292.0,228.6 293.0,210.7 294.0,221.2 295.0,216.9 296.0,221.3 297.0,227.1 298.0,220.7 299.0,226.1 300.0,220.2 301.0,221.2 302.0,221.1 303.0,226.6 304.0,220.1 305.0,224.4 306.0,221.8 307.0,218.4 308.0,228.2 309.0,224.2 310.0,214.7 311.0,224.4 312.0,225.8 313.0,223.0 314.0,231.2 315.0,225.8 316.0,211.7 317.0,228.3 318.0,226.6 319.0,212.6 320.0,214.0 321.0,214.6 322.0,228.5 323.0,223.5 324.0,226.1 325.0,227.1 326.0,232.2 327.0,226.9 328.0,222.6 329.0,225.2 330.0,223.4 331.0,226.4 332.0,222.2 333.0,221.3 334.0,223.4 335.0,217.4 336.0,216.7 337.0,227.0 338.0,224.4 339.0,224.5 340.0,227.1 341.0,229.1 342.0,227.3 343.0,228.1 344.0,221.0 345.0,215.6 346.0,220.0 347.0,219.9 348.0,224.8 349.0,225.7 350.0,224.8 351.0,230.1 352.0,229.6 353.0,227.7 354.0,218.0 355.0,228.2 356.0,226.2 357.0,227.7 358.0,226.6 359.0,225.1 360.0,227.2 361.0,218.6 362.0,227.1 363.0,225.4 364.0,224.8 365.0,219.6 366.0,228.1 367.0,226.6 368.0,227.4 369.0,228.3 370.0,229.8"/><polyline class="edge-dim" points="71.0,256.0 72.0,249.3 73.0,242.7 74.0,236.0 75.0,229.3 76.0,222.7 77.0,216.0 78.0,209.3 79.0,202.7 80.0,196.0 81.0,189.3 82.0,182.7 83.0,176.0 84.0,169.3 85.0,162.7 86.0,156.0 87.0,149.3 88.0,142.7 89.0,136.0 90.0,129.3 91.0,122.7 92.0,116.0 93.0,109.3 94.0,102.7 95.0,96.0 96.0,89.3 97.0,82.7 98.0,76.0 99.0,69.3 100.0,62.7 101.0,56.0 102.0,56.0 103.0,56.0 104.0,56.1 105.0,56.1 106.0,56.2 107.0,56.2 108.0,56.3 109.0,56.4 110.0,56.5 111.0,56.7 112.0,56.8 113.0,57.0 114.0,57.1 115.0,57.3 116.0,57.5 117.0,57.7 118.0,57.9 119.0,58.2 120.0,58.4 121.0,58.7 122.0,59.0 123.0,59.3 124.0,59.6 125.0,59.9 126.0,60.2 127.0,60.5 128.0,60.9 129.0,61.3 130.0,61.6 131.0,62.0 132.0,62.4 133.0,62.9 134.0,63.3 135.0,63.7 136.0,64.2 137.0,64.6 138.0,65.1 139.0,65.6 140.0,66.1 141.0,66.6 142.0,67.2 143.0,67.7 144.0,68.3 145.0,68.8 146.0,69.4 147.0,70.0 148.0,70.6 149.0,71.2 150.0,71.8 151.0,72.5 152.0,73.1 153.0,73.8 154.0,74.4 155.0,75.1 156.0,75.8 157.0,76.5 158.0,77.2 159.0,77.9 160.0,78.7 161.0,79.4 162.0,80.1 163.0,80.9 164.0,81.7 165.0,82.5 166.0,83.3 167.0,84.1 168.0,84.9 169.0,85.7 170.0,86.5 171.0,87.4 172.0,88.2 173.0,89.1 174.0,90.0 175.0,90.8 176.0,91.7 177.0,92.6 178.0,93.5 179.0,94.4 180.0,95.4 181.0,96.3 182.0,97.2 183.0,98.2 184.0,99.1 185.0,100.1 186.0,101.0 187.0,102.0 188.0,103.0 189.0,104.0 190.0,105.0 191.0,106.0 192.0,107.0 193.0,108.0 194.0,109.1 195.0,110.1 196.0,111.1 197.0,112.2 198.0,113.2 199.0,114.3 200.0,115.3 201.0,116.4 202.0,117.5 203.0,118.5 204.0,119.6 205.0,120.7 206.0,121.8 207.0,122.9 208.0,124.0 209.0,125.1 210.0,126.2 211.0,127.3 212.0,128.4 213.0,129.6 214.0,130.7 215.0,131.8 216.0,132.9 217.0,134.1 218.0,135.2 219.0,136.3 220.0,137.5 221.0,138.6 222.0,139.8 223.0,140.9 224.0,142.1 225.0,143.2 226.0,144.4 227.0,145.5 228.0,146.7 229.0,147.9 230.0,149.0 231.0,150.2 232.0,151.3 233.0,152.5 234.0,153.7 235.0,154.8 236.0,156.0 237.0,157.2 238.0,158.3 239.0,159.5 240.0,160.7 241.0,161.8 242.0,163.0 243.0,164.1 244.0,165.3 245.0,166.5 246.0,167.6 247.0,168.8 248.0,169.9 249.0,171.1 250.0,172.2 251.0,173.4 252.0,174.5 253.0,175.7 254.0,176.8 255.0,177.9 256.0,179.1 257.0,180.2 258.0,181.3 259.0,182.4 260.0,183.6 261.0,184.7 262.0,185.8 263.0,186.9 264.0,188.0 265.0,189.1 266.0,190.2 267.0,191.3 268.0,192.4 269.0,193.5 270.0,194.5 271.0,195.6 272.0,196.7 273.0,197.7 274.0,198.8 275.0,199.8 276.0,200.9 277.0,201.9 278.0,202.9 279.0,204.0 280.0,205.0 281.0,206.0 282.0,207.0 283.0,208.0 284.0,209.0 285.0,210.0 286.0,211.0 287.0,211.9 288.0,212.9 289.0,213.8 290.0,214.8 291.0,215.7 292.0,216.6 293.0,217.6 294.0,218.5 295.0,219.4 296.0,220.3 297.0,221.2 298.0,222.0 299.0,222.9 300.0,223.8 301.0,224.6 302.0,225.5 303.0,226.3 304.0,227.1 305.0,227.9 306.0,228.7 307.0,229.5 308.0,230.3 309.0,231.1 310.0,231.9 311.0,232.6 312.0,233.3 313.0,234.1 314.0,234.8 315.0,235.5 316.0,236.2 317.0,236.9 318.0,237.6 319.0,238.2 320.0,238.9 321.0,239.5 322.0,240.2 323.0,240.8 324.0,241.4 325.0,242.0 326.0,242.6 327.0,243.2 328.0,243.7 329.0,244.3 330.0,244.8 331.0,245.4 332.0,245.9 333.0,246.4 334.0,246.9 335.0,247.4 336.0,247.8 337.0,248.3 338.0,248.7 339.0,249.1 340.0,249.6 341.0,250.0 342.0,250.4 343.0,250.7 344.0,251.1 345.0,251.5 346.0,251.8 347.0,252.1 348.0,252.4 349.0,252.7 350.0,253.0 351.0,253.3 352.0,253.6 353.0,253.8 354.0,254.1 355.0,254.3 356.0,254.5 357.0,254.7 358.0,254.9 359.0,255.0 360.0,255.2 361.0,255.3 362.0,255.5 363.0,255.6 364.0,255.7 365.0,255.8 366.0,255.8 367.0,255.9 368.0,255.9 369.0,256.0 370.0,256.0"/><text class="t-tick" x="70.0" y="272.0" text-anchor="middle">0</text><text class="t-tick" x="220.0" y="272.0" text-anchor="middle">150</text><text class="t-tick" x="370.0" y="272.0" text-anchor="middle">300</text><text class="t-muted" x="220.0" y="290.0" text-anchor="middle">step</text><text class="t-note" x="460.0" y="46.0" text-anchor="start">validation accuracy (1,000 pictures)</text><line class="grid" x1="460" y1="256.0" x2="760" y2="256.0"/><text class="t-tick" x="454.0" y="260.0" text-anchor="end">0%</text><line class="grid" x1="460" y1="156.0" x2="760" y2="156.0"/><text class="t-tick" x="454.0" y="160.0" text-anchor="end">50%</text><line class="grid" x1="460" y1="56.0" x2="760" y2="56.0"/><text class="t-tick" x="454.0" y="60.0" text-anchor="end">100%</text><polyline class="l3" points="460.0,236.0 465.0,59.4 470.0,58.0 485.0,58.0 510.0,57.8 560.0,57.2 610.0,56.8 660.0,56.6 710.0,56.6 760.0,56.6"/><g class="mark"><title>step 0: 10.0%</title><circle class="s3 ring" cx="460.0" cy="236.0" r="4.5"/></g><g class="mark"><title>step 5: 98.3%</title><circle class="s3 ring" cx="465.0" cy="59.4" r="4.5"/></g><g class="mark"><title>step 10: 99.0%</title><circle class="s3 ring" cx="470.0" cy="58.0" r="4.5"/></g><g class="mark"><title>step 25: 99.0%</title><circle class="s3 ring" cx="485.0" cy="58.0" r="4.5"/></g><g class="mark"><title>step 50: 99.1%</title><circle class="s3 ring" cx="510.0" cy="57.8" r="4.5"/></g><g class="mark"><title>step 100: 99.4%</title><circle class="s3 ring" cx="560.0" cy="57.2" r="4.5"/></g><g class="mark"><title>step 150: 99.6%</title><circle class="s3 ring" cx="610.0" cy="56.8" r="4.5"/></g><g class="mark"><title>step 200: 99.7%</title><circle class="s3 ring" cx="660.0" cy="56.6" r="4.5"/></g><g class="mark"><title>step 250: 99.7%</title><circle class="s3 ring" cx="710.0" cy="56.6" r="4.5"/></g><g class="mark"><title>step 300: 99.7%</title><circle class="s3 ring" cx="760.0" cy="56.6" r="4.5"/></g><text class="t-tick" x="475.0" y="81.4" text-anchor="start">98.3% at step 5</text><text class="t-tick" x="470.0" y="240.0" text-anchor="start">10.0% at step 0</text><text class="t-tick" x="756.0" y="46.6" text-anchor="end">99.7%</text><text class="t-tick" x="460.0" y="272.0" text-anchor="middle">0</text><text class="t-tick" x="610.0" y="272.0" text-anchor="middle">150</text><text class="t-tick" x="760.0" y="272.0" text-anchor="middle">300</text><text class="t-muted" x="610.0" y="290.0" text-anchor="middle">step</text></svg><figcaption>Our fine-tuning run of ViT-B/16 (ImageNet-21k weights) on Imagenette, 300 steps of 32 pictures. Left: the training loss of every step, from ln 10 down to about 0.3, with the learning rate dashed (30 warm-up steps, then cosine to 0). Right: accuracy on 1,000 validation pictures, 10.0% at step 0, 98.3% at step 5 and 99.7% at the end.</figcaption></figure>

Two more numbers. Clipping was active in 292 of the 300 steps. With only 32 pictures the gradient is noisy and long, so it was nearly always cut to length 1. The real step still varies with the momentum and the learning rate.

On all 3,925 test pictures, the averaged weights ended at 99.52%, against 99.57% for the last ones. That is a difference of two pictures, so this run cannot tell whether averaging helps. (The log counts 1,000 pictures until the last step.)

**What this run cannot show.** The ten classes are easy, and ImageNet-21k has labels for them, so the body knew such things already. We made one run with one learning rate. It shows how the recipe works, not how good it is.

> [!TAKEAWAYS]
> - Fine-tuning uses SGD with momentum 0.9, batches of 512, cosine decay, no weight decay, and clipping at length 1.
> - Momentum adds up past gradients, so one weak push the other way does not turn the direction.
> - The runs are short: 500 to 20,000 steps, against about 518,000 for pre-training ViT-B/16 on JFT.
> - Learning rates are chosen on training pictures that were set aside, never on the test.
> - In our run, 5 steps brought the accuracy from 10.0% to 98.3%. The body already knew how to see.

## Check yourself

<details><summary>Why no weight decay in fine-tuning?</summary>

Weight decay pulls every weight towards zero. In fine-tuning the weights start at good values from pre-training, and a pull to zero would move them away from there.

</details>

<details><summary>The accuracy is 98.3% and the loss is almost at its start value. Is something broken?</summary>

No. The right class already has the highest score, so the answer is right. But all scores are close together, so the model gives the right class only a little more than 10%. The loss sees that, the accuracy does not.

</details>

**Try it yourself.** Two tensors have the gradients $$[6]$$ and $$[0, 8]$$. What does clipping at length 1 make of them?

<details><summary>Answer</summary>

The length is $$\sqrt{36 + 64} = 10$$. Divide by 10: $$[0.6]$$ and $$[0, 0.8]$$.

</details>

Next: fine-tuning still costs thousands of steps. There is [a test that needs none](vit-few-shot-test.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [the model from ImageNet-21k](https://huggingface.co/google/vit-base-patch16-224-in21k) · [Imagenette](https://github.com/fastai/imagenette) · [vit_part3_setup.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_setup.py) · [vit_part3_finetune.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_finetune.py)

<figure><img src="/img/papers/vit/part3_finetune-run.png" alt="Terminal output of vit_part3_finetune.py: the zero head at step 0 with the loss ln 10 and no gradient in the body, the random head for comparison, and the 300-step fine-tuning run with loss, learning rate, gradient norm and validation accuracy" loading="lazy" /><figcaption>The real output of vit_part3_finetune.py.</figcaption></figure>

