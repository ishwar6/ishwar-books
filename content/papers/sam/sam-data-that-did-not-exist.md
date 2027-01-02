---
title: "The Data That Did Not Exist"
description: "A billion masks cannot be drawn by hand. The introduction tells how SAM helped to make its own training data, how large the result is, and how the team tested it."
part: 1.5
covers: "§1 (Data engine to Release), Figure 2"
date: 2026-10-15
tags: [sam, segmentation, foundation-models, computer-vision]
---

Ask a person to outline every leaf, window and button in one photo. After an hour they are still at it. Now ask for eleven million photos.

SAM needs masks in such numbers, and the largest collection before it had 2.7 million. **Where do a billion masks come from, and how do you check what nobody drew?** The rest of the introduction gives a first answer. Later pages of the series open each piece.

## The data engine {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Data engine paragraph: To achieve strong generalization to new data distributions, we found it necessary to train SAM on a large and diverse set of masks, beyond any segmentation dataset that already exists. While a typical approach for foundation models is to obtain data online, masks are not naturally abundant and thus we need an alternative strategy. Our solution is to build a data engine, i.e., we co-develop our model with model-in-the-loop dataset annotation. Our data engine has three stages: assisted-manual, semi-automatic, and fully automatic. In the first stage, SAM assists annotators in annotating masks, similar to a classic interactive segmentation setup. In the second stage, SAM can automatically generate masks for a subset of objects by prompting it with likely object locations and annotators focus on annotating the remaining objects,](/img/papers/sam/p1-intro-data-1.png)](/img/papers/sam/p1-intro-data-1.png)
>
> **What it says:** SAM needs "a large and diverse set of masks, beyond any segmentation dataset that already exists". Foundation models usually get their data online, but "masks are not naturally abundant". The solution is "model-in-the-loop dataset annotation" in "three stages: assisted-manual, semi-automatic, and fully automatic".
>
> **What it means:**
>
> The team learned from experiments that SAM needs very many masks. [One of them](sam-what-matters-most.md) changes only the amount of data. With 0.1 million pictures, SAM is clearly worse. With 1 million pictures, it is almost as good as with all 11 million. So "large" means millions of pictures, not thousands.
>
> GPT-3 and CLIP got their data online, but masks are rare on the web. So the team made the masks, and the model and the data grew together.
>
> How can SAM help to make the masks that it needs for its own training?
>
> It did not start from zero. A first SAM learned from public datasets. People used it to draw new masks (assisted-manual), and the team trained it again on those masks. Then it did the easy objects, and people did the others (semi-automatic).
>
> Last, a special SAM made all the masks alone (fully automatic). Those masks trained the SAM that the paper tests.

> [!PAPER] · §1 Introduction · page 2
> [![The end of the Data engine paragraph: helping increase mask diversity. In the final stage, we prompt SAM with a regular grid of foreground points, yielding on average about 100 high-quality masks per image](/img/papers/sam/p1-intro-data-2.png)](/img/papers/sam/p1-intro-data-2.png)
>
> **What it says:** in the last stage, SAM gets "a regular grid of foreground points", and it gives "on average ∼100 high-quality masks per image".
>
> **What it means:**
>
> A "regular grid" is a set of points at equal distances over the full picture, as the holes in a net. Imagine a person who clicks once on each point of a 32 × 32 net over the photo. That is 1,024 clicks. Each click gives three masks, so there are up to 3,072 masks. Clicks on 20 zoomed pieces of the photo raise this to 9,216.
>
> Many are bad, and many are copies of each other. A filter keeps the good ones, and about 100 stay.
>
> No person does these clicks: a program does them. This is how one model can label 11 million pictures.

The three stages, in short ([the data engine](part-4-data-engine-and-sa-1b.md) gives the details):

1. **Assisted-manual.** A person clicks, SAM proposes a mask, and the person corrects it. 4.3 million masks on 120,000 pictures.
2. **Semi-automatic.** SAM first adds the masks that it is sure of. The person then labels the objects that SAM missed. 5.9 million more masks on 180,000 pictures.
3. **Fully automatic.** SAM gets a grid of 32 × 32 points on each picture and makes all the masks. 1.1 billion masks on 11 million pictures.

> [!DEFINITION] Model-in-the-loop
> A way to make data where a model helps the people who label the data. The model proposes an answer, and a person accepts or corrects it. The corrected data then trains a better model.

## The dataset {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Dataset paragraph: Our final dataset, SA-1B, includes more than 1B masks from 11M licensed and privacy-preserving images. SA-1B, collected fully automatically using the final stage of our data engine, has 400 times more masks than any existing segmentation dataset, and as we verify extensively, the masks are of high quality and diversity. Beyond its use in training SAM to be robust and general, we hope SA-1B becomes a valuable resource for research aiming to build new foundation models](/img/papers/sam/p1-intro-dataset.png)](/img/papers/sam/p1-intro-dataset.png)
>
> **What it says:** SA-1B has "more than 1B masks from 11M licensed and privacy-preserving images". It was "collected fully automatically", and it has "400× more masks than any existing segmentation dataset".
>
> **What it means:**
>
> No person drew the released masks. SAM drew all 1.1 billion of them, about 100 on each picture. The largest dataset before SA-1B had about 2.7 million masks, so SA-1B has about 400 times more.
>
> But SAM made its own training data. If SAM makes a type of error, the dataset contains the same error. So the team checked the masks. People corrected the masks on 500 pictures, and the team compared each SAM mask with its corrected mask. For 94% of the pairs, the overlap was more than 90% ([the dataset](sam-sa-1b-the-dataset.md) explains this check).
>
> This tests the masks that exist. An object that SAM missed has no mask, so the test cannot see it.

The paper's Figure 6 gives the size of the other datasets. We put them on one scale:

<figure class="fig"><svg viewBox="0 0 760 254" role="img" aria-label="SA-1B has 1,129 million masks on 11 million images, against 2.7 million masks for Open Images, the largest earlier set."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Masks in each dataset, in millions (log scale)</text><line class="grid" x1="120.0" y1="48.0" x2="120.0" y2="224.0"/><text class="t-muted" x="120.0" y="240.0" text-anchor="middle">0.1M</text><line class="grid" x1="193.7" y1="48.0" x2="193.7" y2="224.0"/><text class="t-muted" x="193.7" y="240.0" text-anchor="middle">1M</text><line class="grid" x1="267.4" y1="48.0" x2="267.4" y2="224.0"/><text class="t-muted" x="267.4" y="240.0" text-anchor="middle">10M</text><line class="grid" x1="341.1" y1="48.0" x2="341.1" y2="224.0"/><text class="t-muted" x="341.1" y="240.0" text-anchor="middle">100M</text><line class="grid" x1="414.8" y1="48.0" x2="414.8" y2="224.0"/><text class="t-muted" x="414.8" y="240.0" text-anchor="middle">1B</text><text class="t-tick t-strong" x="110.0" y="74.0" text-anchor="end">SA-1B</text><g class="mark"><title>SA-1B: 1129M masks on 11M images</title><rect class="s3" x="120" y="60" width="298.7" height="20" rx="3"/></g><text class="t-val" x="426.7" y="75.0" text-anchor="start">1,129M masks · 11M images · 103 per image</text><text class="t-tick" x="110.0" y="108.0" text-anchor="end">Open Images</text><g class="mark"><title>Open Images: 2.7M masks on 1M images</title><rect class="s1" x="120" y="94" width="105.5" height="20" rx="3"/></g><text class="t-val" x="233.5" y="109.0" text-anchor="start">2.7M masks · 1M images · 3 per image</text><text class="t-tick" x="110.0" y="142.0" text-anchor="end">LVIS v1</text><g class="mark"><title>LVIS v1: 1.5M masks on 0.12M images</title><rect class="s1" x="120" y="128" width="86.7" height="20" rx="3"/></g><text class="t-val" x="214.7" y="143.0" text-anchor="start">1.5M masks · 0.12M images · 12 per image</text><text class="t-tick" x="110.0" y="176.0" text-anchor="end">COCO</text><g class="mark"><title>COCO: 0.9M masks on 0.123M images</title><rect class="s1" x="120" y="162" width="70.3" height="20" rx="3"/></g><text class="t-val" x="198.3" y="177.0" text-anchor="start">0.9M masks · 0.123M images · 7 per image</text><text class="t-tick" x="110.0" y="210.0" text-anchor="end">ADE20K</text><g class="mark"><title>ADE20K: 0.7M masks on 0.028M images</title><rect class="s1" x="120" y="196" width="62.3" height="20" rx="3"/></g><text class="t-val" x="190.3" y="211.0" text-anchor="start">0.7M masks · 0.028M images · 25 per image</text></svg><figcaption>Masks in each dataset, on a log scale. SA-1B has 1,129 million masks on 11 million pictures, about 103 masks for each picture. Open Images, the largest earlier dataset, has 2.7 million masks on 1 million pictures.</figcaption></figure>

The ratios are simple divisions:

$$
\frac{1129 \text{M masks}}{2.7 \text{M masks}} \approx 418, \qquad \frac{11 \text{M images}}{1 \text{M images}} = 11, \qquad \frac{1129 \text{M}}{11 \text{M}} \approx 103 \text{ masks per image}
$$

The paper rounds the first ratio down to "400×". It also says that SA-1B has "36× more masks per image" than Open Images. With the rounded numbers of the figure we get $$103 / 2.7 \approx 38$$. The small difference comes from the rounding of the dataset sizes.

> [!DEFINITION] Log scale
> An axis where each step multiplies the value by the same number, for example by 10: 1, 10, 100, 1,000. A log scale lets you show 0.7 million and 1,129 million on the same chart. On a normal axis, the small bars would be too short to see.

Page 3 of the paper shows sample pictures of SA-1B with all their masks:

> [!PAPER] · Figure 2 · page 3
> [![Figure 2 of the paper: a full page of photos with coloured masks over them, in rows grouped by the number of masks per image, from fewer than 50 masks to more than 500 masks. The caption says that SA-1B contains 11M diverse, high-resolution, licensed, and privacy protecting images and 1.1B high-quality segmentation masks, annotated fully automatically by SAM](/img/papers/sam/p1-figure2.png)](/img/papers/sam/p1-figure2.png)
>
> **What it says:** SA-1B has "11M diverse, high-resolution, licensed, and privacy protecting images and **1.1B high-quality segmentation masks**". The masks "were **annotated fully automatically by SAM**". The rows group the pictures by the number of masks, from fewer than 50 to more than 500. On average there are "∼100 masks per image".
>
> **What it means:**
>
> Each coloured shape is one mask, and SAM made all of them. The pictures are in rows by the number of masks, from fewer than 50 to more than 500. The original pictures are large: 3,300 × 4,950 pixels on average, about 50 times more pixels than our cat photo.
>
> Look at the bottom rows, with more than 500 masks. The masks cover small things: windows, leaves, stones and pieces of food. A person does not label 500 objects in one picture, because it takes hours. Also look closely: a mask of a window can be inside a mask of a house. One pixel can be in many masks. This is different from semantic segmentation, where each pixel has only one class.

The names in the figure stand for these datasets:

| Short name | Paper | Year | What it is, in one line | Role in the SAM paper |
|---|---|---|---|---|
| COCO [66] | Lin et al., [*Microsoft COCO: Common Objects in Context*](https://arxiv.org/abs/1405.0312) | 2014 | 123,000 pictures with masks of 80 object types | a dataset that SA-1B is compared to |
| LVIS [44] | Gupta et al., [*LVIS: A Dataset for Large Vocabulary Instance Segmentation*](https://arxiv.org/abs/1908.03195) | 2019 | high-quality masks for more than 1,000 object types | a dataset that SA-1B is compared to |
| Open Images [60] | Kuznetsova et al., [*The Open Images Dataset V4*](https://arxiv.org/abs/1811.00982) | 2020 | 9 million pictures; 2.7 million masks in the version that SAM compares to | the largest earlier set of masks |
| ADE20K [117] | Zhou et al., [*Semantic Understanding of Scenes through the ADE20K Dataset*](https://arxiv.org/abs/1608.05442) | 2019 | 28,000 scene pictures with many masks each | the dataset with the most masks per picture before SA-1B |

## Responsible AI {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Responsible AI paragraph: We study and report on potential fairness concerns and biases when using SA-1B and SAM. Images in SA-1B span a geographically and economically diverse set of countries and we found that SAM performs similarly across different groups of people. Together, we hope this will make our work more equitable for real-world use cases. We provide model and dataset cards in the appendix](/img/papers/sam/p1-intro-rai.png)](/img/papers/sam/p1-intro-rai.png)
>
> **What it says:** the team studies "potential fairness concerns and biases". The pictures come from "a geographically and economically diverse set of countries". SAM "performs similarly across different groups of people".
>
> **What it means:**
>
> The team asks two questions. Does the data come mostly from some places? Does the model work less well for some people? The pictures come from many countries, rich and poor. The team also tested masks of people in groups by perceived gender, age and skin tone. "Model and dataset cards" are short standard documents that tell what a model or a dataset is for, and what its limits are.
>
> The paper says "similarly", not "identically", and this is a careful word. In Appendix C, the team finds one bias. With one click, SAM segments the clothing of people who look masculine better than the clothing of people who look feminine. With three clicks, the difference is much smaller. The [fairness page](sam-fairness.md) shows the numbers.

> [!DEFINITION] Bias (in data)
> A dataset has a bias when some groups or some situations occur much more than in the real world. A model that has training on biased data can work less well for the groups that occur less.

## The experiments {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Experiments paragraph: We extensively evaluate SAM. First, using a diverse new suite of 23 segmentation datasets, we find that SAM produces high-quality masks from a single foreground point, often only slightly below that of the manually annotated ground truth. Second, we find consistently strong quantitative and qualitative results on a variety of downstream tasks under a zero-shot transfer protocol using prompt engineering, including edge detection, object proposal generation, instance segmentation, and a preliminary exploration of text-to-mask prediction. These results suggest that SAM can be used out-of-the-box with prompt engineering to solve a variety of tasks involving object and image distributions beyond SAM's training data. Nevertheless, room for improvement remains, as we discuss in section 8](/img/papers/sam/p1-intro-exp.png)](/img/papers/sam/p1-intro-exp.png)
>
> **What it says:** the team tests SAM on "23 segmentation datasets". From "a single foreground point", SAM's masks are "often only slightly below" the masks that people drew. SAM also does "edge detection, object proposal generation, instance segmentation, and a preliminary exploration of text-to-mask prediction", all zero-shot.
>
> **What it means:**
>
> The team tests SAM on 23 datasets with very different pictures: underwater, cells, X-ray pictures, paintings and more. On seven of them, people also gave marks from 1 to 10 for masks from one click.
>
> On some sets, SAM was close to the masks that people drew (8.3 against 8.5 on VISOR). On others it was not (7.1 against 9.3 on iShape). Then SAM does three jobs that it never had training for: edge detection, object proposals and instance segmentation (the table below explains each one). It also gets a first, incomplete test with text prompts, and these results are weaker.
>
> The trick in each experiment is the prompt. For each job, the team writes a small program that makes the right hints, and the model stays the same. Only the test with text needed a special version of SAM. This is the real test of the claim "foundation model".

> [!DEFINITION] Ground truth
> The correct answer for a test example, usually made by people. For segmentation, the ground truth is the mask that an annotator drew. A model's mask is compared to it, for example with IoU.

<figure class="fig"><svg viewBox="0 0 760 210" role="img" aria-label="Zero-shot transfer: SAM is trained once on SA-1B and then used without more training on new kinds of pictures such as underwater, microscope, X-ray and painting images."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-2" x="20.0" y="40.0" width="200.0" height="110.0" rx="12"/><text class="t-title" x="120.0" y="66.0" text-anchor="middle">Training data</text><text class="t-note" x="120.0" y="92.0" text-anchor="middle">SA-1B: 11M photos,</text><text class="t-note" x="120.0" y="112.0" text-anchor="middle">1.1B masks</text><line class="edge" x1="224.0" y1="95.0" x2="280.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-on" x="284.0" y="60.0" width="150.0" height="70.0" rx="12"/><text class="t-title" x="359.0" y="92.0" text-anchor="middle">SAM</text><text class="t-tick" x="359.0" y="112.0" text-anchor="middle">no more training</text><line class="edge" x1="438.0" y1="95.0" x2="500.0" y2="34.0" marker-end="url(#ah)"/><rect class="box-1" x="504.0" y="20.0" width="236.0" height="22.0" rx="6"/><text class="t-tick" x="622.0" y="35.0" text-anchor="middle">underwater</text><line class="edge" x1="438.0" y1="95.0" x2="500.0" y2="60.0" marker-end="url(#ah)"/><rect class="box-1" x="504.0" y="46.0" width="236.0" height="22.0" rx="6"/><text class="t-tick" x="622.0" y="61.0" text-anchor="middle">microscope cells</text><line class="edge" x1="438.0" y1="95.0" x2="500.0" y2="86.0" marker-end="url(#ah)"/><rect class="box-1" x="504.0" y="72.0" width="236.0" height="22.0" rx="6"/><text class="t-tick" x="622.0" y="87.0" text-anchor="middle">X-ray of bags</text><line class="edge" x1="438.0" y1="95.0" x2="500.0" y2="112.0" marker-end="url(#ah)"/><rect class="box-1" x="504.0" y="98.0" width="236.0" height="22.0" rx="6"/><text class="t-tick" x="622.0" y="113.0" text-anchor="middle">paintings</text><line class="edge" x1="438.0" y1="95.0" x2="500.0" y2="138.0" marker-end="url(#ah)"/><rect class="box-1" x="504.0" y="124.0" width="236.0" height="22.0" rx="6"/><text class="t-tick" x="622.0" y="139.0" text-anchor="middle">drone views</text><line class="edge" x1="438.0" y1="95.0" x2="500.0" y2="164.0" marker-end="url(#ah)"/><rect class="box-1" x="504.0" y="150.0" width="236.0" height="22.0" rx="6"/><text class="t-tick" x="622.0" y="165.0" text-anchor="middle">kitchen, first-person</text><text class="t-muted" x="20.0" y="196.0" text-anchor="start">Zero-shot: the test pictures and tasks were never in the training data, and SAM gets no extra training for them.</text></svg><figcaption>Zero-shot transfer. SAM learned its masks only from SA-1B. It is then used with no more training on new types of pictures: underwater, microscope cells, X-ray pictures of bags, paintings, drone views and first-person kitchen video.</figcaption></figure>

The five experiments go from low-level to high-level vision ([the experiments](part-5-zero-shot-experiments.md)):

| Experiment | Prompt | What SAM must give |
|---|---|---|
| Single point to mask | one point in the object | the object's mask |
| Edge detection | a 16 × 16 grid of points | the edges between all objects |
| Object proposals | a 64 × 64 grid of points | masks of all possible objects, with no names (at most 1,000 count) |
| Instance segmentation | the boxes of a detector | one mask for each object that the detector found and named |
| Text to mask | a short text such as "a wheel" | the mask of the object in the text |

## The release {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Release paragraph: We are releasing the SA-1B dataset for research purposes and making SAM available under a permissive open license (Apache 2.0) at segment-anything.com. We also showcase SAM's capabilities with an online demo](/img/papers/sam/p1-intro-release.png)](/img/papers/sam/p1-intro-release.png)
>
> **What it says:** SA-1B is released "for research purposes". SAM is released "under a permissive open license (Apache 2.0)". There is "an online demo".
>
> **What it means:**
>
> The trained model is open, so anybody can run it and check the claims. The data is for research. Every measurement in this series uses the released weights.

> [!TAKEAWAYS] Key takeaways
> - **The web has few masks,** so the team built a data engine. SAM helps to make the data, and the data makes SAM better.
> - **Three stages:** SAM helps a person (4.3 million masks), a person fills the gaps (5.9 million), and SAM works alone (1.1 billion).
> - **SA-1B** has 1,129 million masks on 11 million pictures, about 103 for each picture, and about 400 times more masks than Open Images.
> - **SAM drew every released mask.** People checked a sample: 94% of the mask pairs have an IoU above 90%.
> - **Five kinds of test:** one point, edges, proposals and instances use the same model with different prompts. The test with text used a special version.

## Check yourself

<details>
<summary>In the last stage, a 32 × 32 grid of points is used. How many masks can it give before the filters?</summary>

There are $$32 \times 32 = 1{,}024$$ points with three masks each, so up to 3,072 for the full picture. With the 20 zoomed pieces, it is 9,216. About 100 stay.

</details>

<details>
<summary>SAM made its own training data. What is the danger, and how did the team look for it?</summary>

An error that SAM makes again and again would also be in the data. So people corrected the masks of 500 pictures, and the team compared each pair.

</details>

<details>
<summary>Why does our chart use a log scale to compare datasets?</summary>

The smallest set has 0.7 million masks and the largest 1,129 million. On a normal axis, the small bars would disappear.

</details>

## Try it yourself

Look at the photo nearest to you and count the things that you could outline in one minute of looking. Compare with the 103 masks of an average SA-1B picture. Which things did you skip, and would SAM skip them too?

**Next:** [The task](part-2-the-task.md) asks what a prompt can be and when a mask is valid.

## The paper and the code

[Segment Anything](https://arxiv.org/abs/2304.02643) (ICCV 2023) · [code and weights](https://github.com/facebookresearch/segment-anything) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/sam)

