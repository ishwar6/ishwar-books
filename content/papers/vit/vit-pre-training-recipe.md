---
title: "The Pre-training Recipe: Adam, Warm-up, Weight Decay"
description: "How ViT is trained on up to 303 million pictures: Adam by hand, the learning rate over half a million steps, Table 3, and a check that the ResNet rivals were not put at a disadvantage."
part: 3.3
covers: "§4.1 (Training), Table 3, Appendix B.1, Appendix D.1, Table 7"
date: 2026-10-17
tags: [vit, vision-transformer, fine-tuning, transfer-learning, computer-vision]
---

A model with 86 million random numbers sees its first pictures. Its first corrections are wild guesses. If it followed them with full force, it could be thrown off course before it has learned anything. How do you lead it safely through half a million steps?

This page reads the training recipe of the Vision Transformer (ViT). You compute three steps of its optimizer by hand. At the end, one appendix checks whether the recipe was fair to the convolutional rivals.

## Pre-training: Adam, a big batch and strong weight decay {§4.1}

> [!PAPER] · §4.1, Training and Fine-tuning
> [![Training and Fine-tuning: we train all models, including ResNets, using Adam (Kingma and Ba, 2015) with beta1 = 0.9, beta2 = 0.999, a batch size of 4096 and apply a high weight decay of 0.1, which we found to be useful for transfer of all models (Appendix D.1 shows that, in contrast to common practices, Adam works slightly better than SGD for ResNets in our setting). We use a linear learning rate warmup and decay, see Appendix B.1 for details](/img/papers/vit/p3-training.png)](/img/papers/vit/p3-training.png)
>
> **What it says:** all models, "including ResNets", are trained "using Adam" with "$$\beta_1 = 0.9, \beta_2 = 0.999$$, a batch size of 4096" and "a high weight decay of 0.1", which was "useful for transfer of all models". The learning rate follows "a linear learning rate warmup and decay".
>
> **What it means:**
>
> Every model in the race gets the same optimizer, batch and warm-up, ResNets included. That is unusual: ResNets are normally trained with plain SGD. The authors checked that Adam suits their ResNets slightly better (Appendix D.1, at the end of this page), so the baseline is not handicapped.
>
> Each piece of the sentence is a dial. Adam decides how each weight moves. The batch says how many pictures each step averages over. Weight decay pulls every weight a little towards zero, and the warm-up and decay set the step size over time. The boxes below define them, and a tiny example shows Adam's arithmetic.

> [!DEFINITION] Gradient, batch and optimizer
> The **gradient** says for each weight in which direction the error grows, and how fast. It is averaged over a **batch** of pictures, here 4,096. The **optimizer** is the rule that turns gradients into changes of the weights.

> [!DEFINITION] Learning rate, warm-up and decay
> The **learning rate** scales every step. A **warm-up** starts it at 0 and raises it in a straight line over the first steps. The first gradients of a fresh model are wild. **Decay** lowers it again towards the end, so the last steps are small and careful. "Linear" decay is a straight line down; "cosine" follows half a cosine wave.

> [!DEFINITION] Weight decay
> At every step, shrink each weight a little towards zero. A model must then "pay" to keep a weight large, so it keeps only the weights that really help. It is a form of regularization: a brake against memorising. The paper calls its value of 0.1 "high".

### Adam, by hand

Think of a hiker in fog. They keep a running sense of which way is downhill. They also remember how steep the ground usually is, and measure each step against that.

Adam does this for each weight $$w$$ alone. It keeps two running averages, of the gradient and of its square. At step $$t$$ it sees the gradient $$g_t$$:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\,g_t^2
$$

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \qquad w_t = w_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

| Sign | Meaning |
|---|---|
| $$m_t$$ | running average of the gradients: the direction. $$\beta_1 = 0.9$$ is how much it remembers |
| $$v_t$$ | running average of the squared gradients: the size. $$\beta_2 = 0.999$$ |
| $$\hat m_t, \hat v_t$$ | the same averages, corrected for their start at 0 |
| $$\eta$$ | the learning rate, which scales each step |
| $$\epsilon$$ | a tiny number, $$10^{-8}$$, so that we never divide by 0 |

**Why the correction?** Both averages start at 0, so at first they are too small. If every gradient were the same number $$g$$, then after $$t$$ steps $$m_t = (1 - \beta_1^t)\,g$$. For step 1 that is $$0.1\,g$$. Dividing by $$1 - \beta_1^t$$ gives back exactly $$g$$.

Start with $$w = 1$$ and $$m_0 = v_0 = 0$$. We use three gradients, 0.5, −0.1 and 0.3, and $$\eta = 0.001$$. To see Adam alone, there is no weight decay here:

```text
  Adam t=1: g= 0.50  m=0.0500  v=0.000250  m_hat=0.5000  v_hat=0.2500  step = lr*m_hat/sqrt(v_hat) = 0.001000  w=0.999000
  Adam t=2: g=-0.10  m=0.0350  v=0.000260  m_hat=0.1842  v_hat=0.1299  step = lr*m_hat/sqrt(v_hat) = 0.000511  w=0.998489
  Adam t=3: g= 0.30  m=0.0615  v=0.000349  m_hat=0.2269  v_hat=0.1166  step = lr*m_hat/sqrt(v_hat) = 0.000665  w=0.997824
  torch.optim.Adam after the same three gradients: w=0.997824  (ours 0.997824)
```

Check step 1 with a pencil. $$m_1 = 0.1 \times 0.5 = 0.05$$ and $$v_1 = 0.001 \times 0.25 = 0.00025$$. The corrections divide by 0.1 and by 0.001, so $$\hat m_1 = 0.5$$ and $$\hat v_1 = 0.25$$. The step is $$0.001 \times 0.5/\sqrt{0.25} = 0.001$$.

The first step of Adam has the length $$\eta$$, whatever the size of the gradient. (The tiny $$\epsilon$$ changes this a little, and a gradient of 0 gives no step.) That is why a warm-up matters. Without it, every weight would jump by the full learning rate at once, on the word of a single batch.

## Table 3: less data, more passes

> [!PAPER] · Table 3
> [![Table 3, hyperparameters for training: ViT-B/16 and B/32 on JFT-300M 7 epochs, base LR 8 times 10 to the minus 4, linear decay, weight decay 0.1, dropout 0.0; ViT-L/32 6e-4; ViT-L/16 7 or 14 epochs, 4e-4; ViT-H/14 14 epochs, 3e-4; ResNets and hybrids similar; ViT-B on ImageNet-21k 90 epochs, 1e-3, weight decay 0.03, dropout 0.1; ViT-L on ImageNet-21k 30 or 90 epochs; ViT on ImageNet 300 epochs, 3e-3, cosine decay, weight decay 0.3, dropout 0.1. Caption: all models are trained with a batch size of 4096 and learning rate warmup of 10k steps. For ImageNet we found it beneficial to additionally apply gradient clipping at global norm 1. Training resolution is 224](/img/papers/vit/p3-table3.png)](/img/papers/vit/p3-table3.png)
>
> **What it says:** on JFT-300M every model trains for 7 or 14 epochs with linear decay, weight decay 0.1 and no dropout; the base learning rate falls as models grow ($$8 \cdot 10^{-4}$$ for ViT-B, $$3 \cdot 10^{-4}$$ for ViT-H). On ImageNet-21k: 30 or 90 epochs, weight decay 0.03, dropout 0.1. On ImageNet: 300 epochs, cosine decay, weight decay 0.3, dropout 0.1. All use "a batch size of 4096 and learning rate warmup of 10k steps"; ImageNet adds "gradient clipping at global norm 1".
>
> **What it means:**
>
> Read the table from top to bottom and a pattern appears. The smaller the dataset, the more epochs. JFT is so big that 7 or 14 passes are enough, with no dropout. ImageNet is small for ViT, so the model sees it 300 times. It then gets dropout and three times the weight decay of JFT, to avoid memorising. The middle row breaks the pattern: on ImageNet-21k the weight decay is the smallest of all, 0.03, but with dropout.
>
> The learning rate shrinks as the model grows. The paper gives no reason. A common one: a bigger model has more weights moving at once, so the same step shakes it more. Note also the single line "Training resolution is 224": all pre-training uses small pictures, and the bigger ones come only at fine-tuning.

> [!DEFINITION] Epoch
> One full pass over the training set. Seven epochs of JFT-300M means that each of its 303 million pictures is seen about seven times.

To turn epochs into steps, multiply by the number of pictures and divide by the batch: $$7 \times 303{,}000{,}000 / 4{,}096 = 517{,}822$$ steps.

```text
  pre-training ViT-B/16 on JFT-300M      :   7 epochs x 303.00M images / batch 4096 =   517,822 steps; warm-up 10,000 =  1.9% of them; base LR 0.0008, linear decay
  pre-training ViT-H/14 on JFT-300M      :  14 epochs x 303.00M images / batch 4096 = 1,035,645 steps; warm-up 10,000 =  1.0% of them; base LR 0.0003, linear decay
  pre-training ViT-B/16 on ImageNet-21k  :  90 epochs x  14.00M images / batch 4096 =   307,617 steps; warm-up 10,000 =  3.3% of them; base LR 0.001, linear decay
  pre-training ViT on ImageNet           : 300 epochs x   1.28M images / batch 4096 =    93,750 steps; warm-up 10,000 = 10.7% of them; base LR 0.003, cosine decay
  ViT-B/16 on JFT: LR at step 5,000 = 4.0e-04 (half way up the warm-up), at 10,000 = 8.0e-04, at the middle of the decay = 4.0e-04
```

The warm-up of 10,000 steps is under 2% of a run on JFT, but almost 11% of a run on ImageNet. The learning rate rises in a straight line, and then falls:

<figure class="fig"><svg viewBox="0 0 800 270" role="img" aria-label="Three learning-rate curves: pre-training on JFT-300M with a short linear warm-up and a long linear decay, ImageNet training with warm-up and cosine decay, and ImageNet fine-tuning with cosine decay from 0.03 to 0 over 20,000 steps."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Learning rate over training (Tables 3 and 4)</text><text class="t-note" x="70.0" y="52.0" text-anchor="start">ViT-B/16 on JFT-300M</text><line class="grid" x1="70" y1="214.0" x2="260" y2="214.0"/><text class="t-tick" x="64.0" y="218.0" text-anchor="end">0</text><line class="grid" x1="70" y1="139.0" x2="260" y2="139.0"/><text class="t-tick" x="64.0" y="143.0" text-anchor="end">4e-4</text><line class="grid" x1="70" y1="64.0" x2="260" y2="64.0"/><text class="t-tick" x="64.0" y="68.0" text-anchor="end">8e-4</text><line class="axis" x1="70" y1="214" x2="260" y2="214"/><polyline class="l1" points="70.0,214.0 71.6,149.3 73.2,84.6 74.7,64.9 76.3,66.1 77.9,67.4 79.5,68.7 81.1,70.0 82.7,71.2 84.2,72.5 85.8,73.8 87.4,75.1 89.0,76.3 90.6,77.6 92.2,78.9 93.7,80.2 95.3,81.4 96.9,82.7 98.5,84.0 100.1,85.3 101.7,86.5 103.2,87.8 104.8,89.1 106.4,90.4 108.0,91.6 109.6,92.9 111.2,94.2 112.7,95.5 114.3,96.7 115.9,98.0 117.5,99.3 119.1,100.6 120.7,101.8 122.2,103.1 123.8,104.4 125.4,105.7 127.0,106.9 128.6,108.2 130.2,109.5 131.7,110.8 133.3,112.0 134.9,113.3 136.5,114.6 138.1,115.9 139.7,117.1 141.2,118.4 142.8,119.7 144.4,121.0 146.0,122.2 147.6,123.5 149.2,124.8 150.7,126.1 152.3,127.3 153.9,128.6 155.5,129.9 157.1,131.2 158.7,132.4 160.2,133.7 161.8,135.0 163.4,136.2 165.0,137.5 166.6,138.8 168.2,140.1 169.7,141.3 171.3,142.6 172.9,143.9 174.5,145.2 176.1,146.4 177.7,147.7 179.2,149.0 180.8,150.3 182.4,151.5 184.0,152.8 185.6,154.1 187.2,155.4 188.7,156.6 190.3,157.9 191.9,159.2 193.5,160.5 195.1,161.7 196.7,163.0 198.2,164.3 199.8,165.6 201.4,166.8 203.0,168.1 204.6,169.4 206.2,170.7 207.7,171.9 209.3,173.2 210.9,174.5 212.5,175.8 214.1,177.0 215.7,178.3 217.2,179.6 218.8,180.9 220.4,182.1 222.0,183.4 223.6,184.7 225.2,186.0 226.7,187.2 228.3,188.5 229.9,189.8 231.5,191.1 233.1,192.3 234.7,193.6 236.2,194.9 237.8,196.2 239.4,197.4 241.0,198.7 242.6,200.0 244.2,201.3 245.7,202.5 247.3,203.8 248.9,205.1 250.5,206.4 252.1,207.6 253.7,208.9 255.2,210.2 256.8,211.5 258.4,212.7 260.0,214.0"/><text class="t-tick" x="70.0" y="230.0" text-anchor="middle">0k</text><text class="t-tick" x="165.0" y="230.0" text-anchor="middle">259k</text><text class="t-tick" x="260.0" y="230.0" text-anchor="middle">518k</text><text class="t-muted" x="165.0" y="248.0" text-anchor="middle">steps; warm-up 10k, linear decay</text><text class="t-note" x="340.0" y="52.0" text-anchor="start">ViT on ImageNet</text><line class="grid" x1="340" y1="214.0" x2="530" y2="214.0"/><text class="t-tick" x="334.0" y="218.0" text-anchor="end">0</text><line class="grid" x1="340" y1="139.0" x2="530" y2="139.0"/><text class="t-tick" x="334.0" y="143.0" text-anchor="end">1.5e-3</text><line class="grid" x1="340" y1="64.0" x2="530" y2="64.0"/><text class="t-tick" x="334.0" y="68.0" text-anchor="end">3.0e-3</text><line class="axis" x1="340" y1="214" x2="530" y2="214"/><polyline class="l1" points="340.0,214.0 341.6,202.3 343.2,190.6 344.7,178.9 346.3,167.1 347.9,155.4 349.5,143.7 351.1,132.0 352.7,120.2 354.2,108.5 355.8,96.8 357.4,85.1 359.0,73.4 360.6,64.0 362.2,64.0 363.7,64.2 365.3,64.3 366.9,64.6 368.5,64.9 370.1,65.2 371.7,65.7 373.2,66.2 374.8,66.7 376.4,67.3 378.0,68.0 379.6,68.7 381.2,69.5 382.7,70.4 384.3,71.3 385.9,72.3 387.5,73.3 389.1,74.4 390.7,75.6 392.2,76.8 393.8,78.0 395.4,79.3 397.0,80.7 398.6,82.1 400.2,83.5 401.7,85.0 403.3,86.6 404.9,88.2 406.5,89.8 408.1,91.5 409.7,93.2 411.2,95.0 412.8,96.8 414.4,98.6 416.0,100.5 417.6,102.4 419.2,104.3 420.7,106.3 422.3,108.3 423.9,110.3 425.5,112.3 427.1,114.4 428.7,116.5 430.2,118.6 431.8,120.7 433.4,122.9 435.0,125.0 436.6,127.2 438.2,129.4 439.7,131.5 441.3,133.7 442.9,135.9 444.5,138.1 446.1,140.3 447.7,142.5 449.2,144.7 450.8,146.9 452.4,149.1 454.0,151.3 455.6,153.4 457.2,155.6 458.7,157.7 460.3,159.8 461.9,161.9 463.5,164.0 465.1,166.1 466.7,168.1 468.2,170.1 469.8,172.1 471.4,174.1 473.0,176.0 474.6,177.9 476.2,179.7 477.7,181.6 479.3,183.4 480.9,185.1 482.5,186.8 484.1,188.5 485.7,190.1 487.2,191.7 488.8,193.3 490.4,194.8 492.0,196.2 493.6,197.6 495.2,198.9 496.7,200.2 498.3,201.5 499.9,202.7 501.5,203.8 503.1,204.9 504.7,205.9 506.2,206.9 507.8,207.8 509.4,208.6 511.0,209.4 512.6,210.1 514.2,210.8 515.7,211.4 517.3,211.9 518.9,212.4 520.5,212.8 522.1,213.2 523.7,213.5 525.2,213.7 526.8,213.9 528.4,214.0 530.0,214.0"/><text class="t-tick" x="340.0" y="230.0" text-anchor="middle">0k</text><text class="t-tick" x="435.0" y="230.0" text-anchor="middle">47k</text><text class="t-tick" x="530.0" y="230.0" text-anchor="middle">94k</text><text class="t-muted" x="435.0" y="248.0" text-anchor="middle">steps; warm-up 10k, cosine</text><text class="t-note" x="600.0" y="52.0" text-anchor="start">fine-tuning on ImageNet</text><line class="grid" x1="600" y1="214.0" x2="770" y2="214.0"/><text class="t-tick" x="594.0" y="218.0" text-anchor="end">0</text><line class="grid" x1="600" y1="139.0" x2="770" y2="139.0"/><text class="t-tick" x="594.0" y="143.0" text-anchor="end">0.015</text><line class="grid" x1="600" y1="64.0" x2="770" y2="64.0"/><text class="t-tick" x="594.0" y="68.0" text-anchor="end">0.030</text><line class="axis" x1="600" y1="214" x2="770" y2="214"/><polyline class="l1" points="600.0,64.0 601.4,64.0 602.8,64.1 604.2,64.2 605.7,64.4 607.1,64.6 608.5,64.9 609.9,65.3 611.3,65.6 612.8,66.1 614.2,66.6 615.6,67.1 617.0,67.7 618.4,68.3 619.8,69.0 621.2,69.7 622.7,70.5 624.1,71.3 625.5,72.2 626.9,73.1 628.3,74.0 629.8,75.1 631.2,76.1 632.6,77.2 634.0,78.3 635.4,79.5 636.8,80.7 638.2,82.0 639.7,83.3 641.1,84.6 642.5,86.0 643.9,87.4 645.3,88.8 646.8,90.3 648.2,91.8 649.6,93.3 651.0,94.9 652.4,96.5 653.8,98.1 655.2,99.8 656.7,101.5 658.1,103.2 659.5,105.0 660.9,106.7 662.3,108.5 663.8,110.3 665.2,112.1 666.6,114.0 668.0,115.8 669.4,117.7 670.8,119.6 672.2,121.5 673.7,123.4 675.1,125.3 676.5,127.3 677.9,129.2 679.3,131.2 680.8,133.1 682.2,135.1 683.6,137.0 685.0,139.0 686.4,141.0 687.8,142.9 689.2,144.9 690.7,146.8 692.1,148.8 693.5,150.7 694.9,152.7 696.3,154.6 697.8,156.5 699.2,158.4 700.6,160.3 702.0,162.2 703.4,164.0 704.8,165.9 706.2,167.7 707.7,169.5 709.1,171.3 710.5,173.0 711.9,174.8 713.3,176.5 714.8,178.2 716.2,179.8 717.6,181.5 719.0,183.1 720.4,184.7 721.8,186.2 723.2,187.7 724.7,189.2 726.1,190.6 727.5,192.0 728.9,193.4 730.3,194.7 731.8,196.0 733.2,197.3 734.6,198.5 736.0,199.7 737.4,200.8 738.8,201.9 740.2,202.9 741.7,203.9 743.1,204.9 744.5,205.8 745.9,206.7 747.3,207.5 748.8,208.3 750.2,209.0 751.6,209.7 753.0,210.3 754.4,210.9 755.8,211.4 757.2,211.9 758.7,212.4 760.1,212.7 761.5,213.1 762.9,213.4 764.3,213.6 765.8,213.8 767.2,213.9 768.6,214.0 770.0,214.0"/><text class="t-tick" x="600.0" y="230.0" text-anchor="middle">0k</text><text class="t-tick" x="685.0" y="230.0" text-anchor="middle">10k</text><text class="t-tick" x="770.0" y="230.0" text-anchor="middle">20k</text><text class="t-muted" x="685.0" y="248.0" text-anchor="middle">steps; cosine, base 0.03</text></svg><figcaption>The learning-rate schedules of Table 3 and Table 4, computed from their numbers. Left: pre-training ViT-B/16 on JFT-300M, a linear warm-up to 8·10⁻⁴ over 10,000 steps, then a straight line down over the remaining 507,822 steps (we assume it ends at 0; the paper does not say). Middle: ViT on ImageNet, the same warm-up to 3·10⁻³ and a cosine decay, 93,750 steps in all. Right: fine-tuning on ImageNet, 20,000 steps of cosine decay from a base of 0.03.</figcaption></figure>

> [!PAPER] · Appendix B.1
> [![Appendix B.1, Training: Table 3 summarizes our training setups for our different models. We found strong regularization to be key when training models from scratch on ImageNet. Dropout, when used, is applied after every dense layer except for the qkv-projections and directly after adding positional- to patch embeddings. Hybrid models are trained with the exact setup as their ViT counterparts. Finally, all training is done on resolution 224](/img/papers/vit/p3-b1-training.png)](/img/papers/vit/p3-b1-training.png)
>
> **What it says:** "strong regularization" is "key when training models from scratch on ImageNet". Dropout is "applied after every dense layer except for the the qkv-projections and directly after adding positional- to patch embeddings". Hybrids use "the exact setup as their ViT counterparts", and "all training is done on resolution 224".
>
> **What it means:**
>
> "From scratch on ImageNet" is the case where ViT struggles. With only 1.3 million pictures and few built-in assumptions, it can memorise the training set. Dropout and weight decay make memorising harder.
>
> The exact placement of dropout is given because it matters for reproduction. Every dense layer gets it, except the one that makes queries, keys and values. The input sequence also gets it, right after the position embeddings are added. The released checkpoints set dropout to 0.0 in their configuration, which is what fine-tuning and inference use.

> [!DEFINITION] Dropout
> During training, set a random share of the numbers in a layer's output to zero (10% for a rate of 0.1). Scale the rest up to keep the average. The network cannot rely on any single number, so it learns more robust patterns. At test time dropout is off.

## Appendix D.1: Adam or SGD for the ResNets? {§D.1}

The ResNets of this paper were also trained with Adam. That is unusual. Was it unfair to them?

> [!PAPER] · Appendix D.1
> [![Appendix D.1, SGD vs. Adam for ResNets: ResNets are typically trained with SGD and our use of Adam as optimizer is quite unconventional. Here we show the experiments that motivated this choice](/img/papers/vit/p4-d1.png)](/img/papers/vit/p4-d1.png)
> [![Appendix D.1 continued: we compare the fine-tuning performance of two ResNets, 50x1 and 152x2, pre-trained on JFT with SGD and Adam. For SGD, we use the hyperparameters recommended by Kolesnikov et al. Results are presented in Table 7. Adam pre-training outperforms SGD pre-training on most datasets and on average. Note that the absolute numbers are lower than those reported by Kolesnikov et al., since we pre-train only for 7 epochs, not 30](/img/papers/vit/p4-d1-text.png)](/img/papers/vit/p4-d1-text.png)
>
> **What it says:** "ResNets are typically trained with SGD and our use of Adam as optimizer is quite unconventional." Two ResNets were pre-trained on JFT with each optimizer and then fine-tuned. "Adam pre-training outperforms SGD pre-training on most datasets and on average." The numbers are lower than BiT's own "since we pre-train only for 7 epochs, not 30".
>
> **What it means:**
>
> This appendix answers a reviewer's natural worry. If the ResNet baselines were trained with an unusual optimizer, maybe they were handicapped, and ViT's win is partly a weak opponent.
>
> The test is direct: train the same ResNet both ways and compare. Adam comes out slightly ahead, so the authors kept one optimizer, Adam, for every model. That keeps the comparison simpler. Learning rates and the number of passes still differ between the models.

> [!DEFINITION] SGD
> The simpler rule: every weight moves by the same learning rate times its gradient, smoothed over the last steps. Adam also divides by the usual size of each weight's gradient. ResNets were mostly trained with SGD, Transformers with Adam.

> [!PAPER] · Table 7
> [![Table 7: fine-tuning ResNet models pre-trained with Adam and SGD. ResNet50 Adam and SGD, ResNet152x2 Adam and SGD, on ImageNet 77.54, 78.24, 84.97, 84.37; CIFAR10 97.67, 97.46, 99.06, 99.07; CIFAR100 86.07, 85.17, 92.05, 91.06; Oxford-IIIT Pets 91.11, 91.00, 95.37, 94.79; Oxford Flowers-102 94.26, 92.06, 98.62, 99.32; Average 89.33, 88.79, 94.01, 93.72](/img/papers/vit/p4-table7.png)](/img/papers/vit/p4-table7.png)
>
> **What it says:** "Fine-tuning ResNet models pre-trained with Adam and SGD": five datasets, two ResNets, two optimizers, and an average row.
>
> **What it means:**
>
> Read across each row: the left pair is ResNet-50, the right pair ResNet152x2. Adam is ahead on the average row for both models, by about half a point and a third of a point.
>
> The rows disagree with each other, though. With SGD, ResNet-50 is better on ImageNet and ResNet152x2 is better on Flowers. "On most datasets" is the honest phrase. Adam wins 7 of the 10 comparisons, as the check below shows.

```text
== 7. Table 7 (Appendix D.1): ResNets pre-trained on JFT with Adam or SGD, then fine-tuned ==
                       R50 Adam   R50 SGD  Adam-SGD  R152x2 Adam  R152x2 SGD  Adam-SGD
  ImageNet                77.54     78.24     -0.70        84.97       84.37     +0.60
  CIFAR10                 97.67     97.46     +0.21        99.06       99.07     -0.01
  CIFAR100                86.07     85.17     +0.90        92.05       91.06     +0.99
  Oxford-IIIT Pets        91.11     91.00     +0.11        95.37       94.79     +0.58
  Oxford Flowers-102      94.26     92.06     +2.20        98.62       99.32     -0.70
  average (ours)          89.33     88.79     +0.54        94.01       93.72     +0.29
  average (table)         89.33     88.79                  94.01       93.72
  Adam is higher in 7 of 10 dataset-model pairs
```

Our averages agree with the table to the last digit. One limit: the test uses short training, 7 epochs. It shows that Adam did not hold the ResNets back in this setting. It does not show that Adam is better for ResNets in general.

> [!TAKEAWAYS]
> - All models, ResNets too, are pre-trained with Adam, batches of 4,096 pictures, a warm-up of 10,000 steps and pictures of 224 pixels.
> - Adam divides a smoothed gradient by its usual size. Its first step has the length of the learning rate, almost exactly.
> - The smaller the dataset, the more passes: 7 or 14 on JFT, 30 or 90 on ImageNet-21k, 300 on ImageNet.
> - Training on ImageNet alone also needs the most protection against memorising: weight decay 0.3 and dropout 0.1.
> - Adam was no handicap for the ResNets. It was better in 7 of 10 comparisons.

## Check yourself

<details><summary>Why does Adam correct its two averages in the first steps?</summary>

The running average starts at 0. After one step it holds only a tenth of the first gradient. The correction removes this false start. After many steps $$\beta_1^t$$ is almost 0, and the correction disappears.

</details>

<details><summary>Why are 7 passes enough on JFT-300M and not on ImageNet?</summary>

Seven passes over 303 million pictures are more than two billion views. Seven passes over ImageNet would be only 9 million. Even with 300 passes, the model gets 384 million views there.

</details>

**Try it yourself.** The first gradient of a weight is −8. With $$\eta = 0.001$$, where does Adam move the weight in step 1?

<details><summary>Answer</summary>

Up by 0.001. $$\hat m_1 = -8$$ and $$\sqrt{\hat v_1} = 8$$, so the fraction is −1. The weight becomes $$w + 0.001$$. The size 8 plays no part.

</details>

Next: the second, much shorter training. [Fine-tuning](vit-fine-tuning-recipe.md) uses another optimizer and other rules.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Adam](https://arxiv.org/abs/1412.6980) · [vit_part3_setup.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_setup.py) · [vit_part4_tables.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_tables.py)

<figure><img src="/img/papers/vit/part3_setup-run.png" alt="Terminal output of vit_part3_setup.py: sequence lengths and compute for each ViT variant, parameter counts from the weight files, the ResNet-50 stage shapes, the Batch Norm and Group Norm example, the schedules of Tables 3 and 4, and Adam, SGD, clipping and Polyak averaging by hand" loading="lazy" /><figcaption>The real output of vit_part3_setup.py (first 60 lines).</figcaption></figure>

