---
title: "SA-1B: Is a Billion Machine-Made Masks Any Good?"
description: "No person drew a single released mask. We read how the team checked them, what the pictures look like, and how you compare the size and the shape of masks between datasets."
part: 4.3
covers: "§5, Figures 2, 5 and 6"
date: 2026-10-17
tags: [sam, segmentation, datasets, data-engine, computer-vision]
---

A student writes a textbook, and the next class learns from it. If the student believed that whales are fish, the whole class will believe it too.

SA-1B has this risk. It is the dataset of the Segment Anything project: 11 million photos with 1.1 billion masks, and a model drew all of them. **How do you check masks that no person drew, and what do you compare them with?** The answer needs a small experiment with professionals and two simple measures of size and shape.

## The dataset: SA-1B {§5}

> [!PAPER] · §5 · page 6
> [![The opening of Section 5: SA-1B has 11M diverse, high-resolution, licensed, and privacy protecting images and 1.1B high-quality segmentation masks, released under a license for research](/img/papers/sam/p4-dataset.png)](/img/papers/sam/p4-dataset.png)
>
> **What it says:** SA-1B "consists of 11M diverse, high-resolution, licensed, and privacy protecting images and 1.1B high-quality segmentation masks". It is released "under a favorable license agreement for certain research uses".
>
> **What it means:**
>
> Each adjective of the first sentence is a promise, and the next paragraphs check them one by one. "Licensed" means that the team has the right to use the photos. Many datasets were collected from the web with no such right. "Privacy protecting" means that faces and number plates are blurred.
>
> We did not download SA-1B, because it is very large. Every number about SA-1B on this page comes from the paper.

Figure 2 shows what the masks look like. Here are its busiest rows ([the whole figure is here](sam-data-that-did-not-exist.md)):

> [!PAPER] · Figure 2 · page 3
> [![The bottom rows of Figure 2: photos with 300 to 400, 400 to 500 and more than 500 masks, such as a market stall, fruit boxes, a café from above, a shop shelf, a mosaic and a pile of fruit, each covered with coloured masks](/img/papers/sam/p4-figure2.png)](/img/papers/sam/p4-figure2.png)
>
> **What it says:** the masks "were annotated *fully automatically* by SAM". The rows group the pictures by the number of masks, and there are "∼100 masks per image on average".
>
> **What it means:**
>
> These are the pictures where the crops pay off: shelves of tins, boxes of fruit, a mosaic of small stones. A mask can be one tin, a part of it or a whole shelf. To draw 500 masks by hand would take a person many hours. A program that clicks thousands of times and keeps the good answers needs no person. The figure does not tell us how many objects SAM missed.

> [!PAPER] · §5 · page 6
> [![The Images paragraph of Section 5: 3300×4950 pixels on average, released with the shortest side at 1500 pixels, much larger than COCO images of about 480×640, faces and licence plates blurred](/img/papers/sam/p4-images.png)](/img/papers/sam/p4-images.png)
>
> **What it says:** the images are "3300×4950 pixels on average", released with the "shortest side set to 1500 pixels". COCO images are "∼480×640 pixels". "Faces and vehicle license plates have been blurred".
>
> **What it means:**
>
> A picture of 3300 × 4950 pixels has 16.3 million pixels, 53 times more than a COCO picture of 480 × 640. Even the released size, 1500 × 2250, has 11 times more pixels than COCO. Large pictures matter for masks: an exact edge needs pixels to sit on.
>
> SAM itself reads only 1024 pixels on the long side. The extra resolution helped the data engine, through the zoomed-in crops, more than the model.

```text
SA-1B pictures: 3300 x 4950 = 16.3M pixels = 53x a COCO picture (480 x 640); released at 1500 x 2250 = 3.38M pixels = 11x COCO
grid spacing on an average SA-1B picture: 103 x 155 px; in the 1024 frame that SAM reads: 32 px
```

> [!PAPER] · §5 · page 6
> [![The Masks paragraph of Section 5: 99.1% of the 1.1B masks were generated fully automatically, and SA-1B only includes automatically generated masks](/img/papers/sam/p4-masks.png)](/img/papers/sam/p4-masks.png)
>
> **What it says:** of the 1.1B masks, "99.1%" were "generated fully automatically". So the quality of the automatic masks is "centrally important". The release "*only includes automatically generated masks*".
>
> **What it means:**
>
> The 99.1% is easy to check.
>
> Stages 1 and 2, with people, gave 10.2 million masks. Stage 3 gave about 1,129 million. So the automatic share is $$1{,}129 / (1{,}129 + 10.2) = 99.1\%$$. 
>
> The last sentence is the surprise. The 10.2 million earlier masks trained the model that made the others, but they are not in the release. The released dataset is all machine-made.
>
> Why? Section 7 of the paper tests it. SAM trained on the automatic masks alone is almost as good as SAM trained on all masks ([what matters most](sam-what-matters-most.md) shows the numbers). One kind of mask also keeps the dataset simple and uniform.

```text
stage 3: 1.1B masks / 11M images = 100 masks per image; share made fully automatically: (1129M - 10.2M) / 1129M = 99.1%
```

## Are the automatic masks good? {§5}

> [!PAPER] · §5 · page 6
> [![The Mask quality paragraph: 500 images with about 50k masks corrected by professional annotators; 94% of pairs have more than 90% IoU and 97% more than 75% IoU; inter-annotator consistency is 85-91% IoU](/img/papers/sam/p4-quality.png)](/img/papers/sam/p4-quality.png)
>
> **What it says:** the team sampled "500 images (∼50k masks)" and asked annotators to "improve the quality of all masks". This gave "pairs of automatically predicted and professionally corrected masks". "94% of pairs have greater than 90% IoU" and "97% of pairs have greater than 75% IoU". For comparison, earlier work puts "inter-annotator consistency at 85-91%" IoU.
>
> **What it means:**
>
> The test is simple. Give SAM's mask to a professional and say "fix it". If the professional changes almost nothing, the mask was good. The IoU between the mask before and after the fix measures how much changed.
>
> For 94% of the masks, the fix changed less than 10% of the union. Now the comparison. In earlier studies, two people who label the same object agree at an IoU of about 85% to 91%. So the automatic masks look good. But be careful: to correct a mask is not the same task as to draw a new one. The numbers do not prove that SAM agrees better than two people do.
>
> There is a catch that the paper does not hide. The annotators started from SAM's mask, and a person who edits a mask tends to keep what is already there. That is why Section 7 adds a second check, human ratings of masks from different sources.

> [!DEFINITION] Inter-annotator consistency
> How much two annotators agree when they label the same thing on their own. For masks, it is the IoU between two people's masks of one object. It is a useful yardstick: if people differ by 10%, a model that differs by 10% is not clearly wrong.

```text
mask quality study: 500 images, ~50k masks -> ~100 masks per image; 94% of ~50k = ~47,000 pairs above 0.90 IoU
```

We cannot repeat this study. It needs professional annotators and the SA-1B pictures.

## Mask properties: where, how many, how big, what shape {§5}

> [!PAPER] · Figure 5 · page 6
> [![Figure 5: five heat maps of mask centre positions, for SA-1B, LVIS v1, COCO, ADE20K and Open Images; SA-1B and ADE20K spread more toward the corners, COCO and Open Images are concentrated at the centre](/img/papers/sam/p4-figure5.png)](/img/papers/sam/p4-figure5.png)
>
> **What it says:** "Image-size normalized mask center distributions" for five datasets.
>
> **What it means:**
>
> Take the centre of every mask, and scale each picture to a unit square. Then pile all the centres into one heat map: a dark spot means "many objects are here". A photographer puts the subject in the middle, so every dataset has a dark centre.
>
> The difference is in the spread. COCO and Open Images have a tight spot: their labels are mostly the main subject. SA-1B is spread over the whole square, with a cross along the middle lines. Its masks cover background objects too, wherever they are.

> [!PAPER] · Figure 6 · page 7
> [![Figure 6: three line charts comparing SA-1B, LVIS v1, COCO, ADE20K and Open Images: number of masks per image, relative segmentation mask size, and concavity; SA-1B has 11× more images and 400× more masks than Open Images](/img/papers/sam/p4-figure6.png)](/img/papers/sam/p4-figure6.png)
>
> [![The Mask properties paragraph: photographer biases, coverage of corners, 36 times more masks per image than Open Images, 3.5 times fewer for ADE20K, relative mask size as the square root of mask area over image area, concavity as 1 minus mask area over convex hull area, stratified sampling, broadly similar concavity](/img/papers/sam/p4-properties.png)](/img/papers/sam/p4-properties.png)
>
> **What it says:** "Common photographer biases are present in all datasets", but SA-1B has "greater coverage of image corners". SA-1B has "36× more masks per image" than Open Images, and ADE20K still has "3.5× fewer masks per image". The relative mask size is the "square root of the mask area divided by image area". The concavity is "1 minus mask area divided by area of mask's convex hull". To compare shapes fairly, the team used "stratified sampling" by size, and found the concavity "broadly similar" to other datasets.
>
> **What it means:**
>
> Figure 6 compares three properties. The left chart counts masks per picture. Most SA-1B pictures have 51 to 200 masks, and most pictures of the other datasets have fewer than 50. The middle chart shows the size of the masks: SA-1B has more small masks, because it has so many masks per picture. The right chart shows the shape: SA-1B masks are as complex as human-drawn masks.
>
> The last point answers a fair worry. A machine might draw only simple blobs, and simple blobs are easy to get right. The concavity curve says no: SA-1B's shapes look like the shapes that people draw.

Two measures need a closer look. The **relative size** of a mask is

$$
s = \sqrt{\frac{\text{mask area}}{\text{picture area}}}
$$

The square root turns an area into a length. A mask that fills a quarter of the picture has $$s = \sqrt{0.25} = 0.5$$. In a square picture, a square mask of that size has half the side length. A long, thin mask with the same area gets the same $$s$$. A mask of 1% of the picture has $$s = 0.1$$.

The **concavity** of a mask is

$$
c = 1 - \frac{\text{mask area}}{\text{convex hull area}}
$$

The **convex hull** is the shape that you get when you stretch a rubber band around the mask. A convex shape, such as a disc or a square, fills its rubber band completely, so $$c = 0$$. A shape with bays and dents leaves empty space inside the band, so $$c$$ grows. A tiny example: a 4 × 4 square with a 2 × 2 bite out of one corner. Its area is 12, its hull cuts the corner diagonally and has area 14, so $$c = 1 - 12/14 = 0.143$$.

```text
tiny example: a 4 x 4 square with a 2 x 2 bite: area 12, convex hull area 14, concavity 1 - 12/14 = 0.143
```

> [!DEFINITION] Convex and concave
> A shape is **convex** when the straight line between any two of its points stays inside the shape: a disc, a square, an egg. A shape is **concave** when some of those lines leave the shape: a crescent, the letter L, a cat with its legs out. The **convex hull** is the smallest convex shape that contains the shape.

> [!DEFINITION] Stratified sampling
> Sampling in groups. Split the masks into bins by size. Then sample from each dataset so that all samples have the same mix of sizes. The paper says that concavity depends on the mask size. With the same mix of sizes, a difference in concavity is not just a difference in size.

The legend of Figure 6 gives the size of each dataset. Our script did the divisions:

```text
dataset sizes (Figure 6 legend): masks per image: SA-1B 103, Open Images 2.7, ADE20K 25, COCO 7.3, LVIS 12.5
  SA-1B / Open Images: images 11x, masks 418x, masks per image 38x; SA-1B / ADE20K masks per image 4.1x (the paper: 3.5x, from exact counts)
```

With the rounded numbers of the legend, we get 38 times and 4.1 times, where the paper says 36 and 3.5. The paper does not explain the gap, and rounding alone is too small to explain the 4.1. So take the ratios as "about 40 times" and "about 4 times".

We can compute the same three properties on our own output. This is a tiny sample, two photos and 130 masks, with crops on both. It is not SA-1B:

```text
cats: 29 masks;  relative size sqrt(area / picture): median 0.057, under 0.1: 20 (69%), 0.1 to 0.3: 6, 0.3 and above: 3
      concavity: median 0.101, mean 0.157, max 0.591;  under 0.1: 14
car: 101 masks;  relative size sqrt(area / picture): median 0.039, under 0.1: 83 (82%), 0.1 to 0.3: 14, 0.3 and above: 4
      concavity: median 0.049, mean 0.074, max 0.591;  under 0.1: 74
both photos: 130 masks, 65.0 per photo (SA-1B: 1.1B / 11M = 100 per image); relative size bins 0-0.05-0.1-0.2-0.3-0.5-0.75-1: [72, 31, 17, 3, 4, 3, 0]
```

<figure class="fig"><svg viewBox="0 0 780 296" role="img" aria-label="Histograms of our final masks. Left: relative size, the square root of the mask area divided by the picture area; most masks are under 0.2. Right: concavity; most masks are under 0.1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Our 130 final masks (two photos): a tiny sample, not SA-1B</text><text class="t-note" x="20.0" y="52.0" text-anchor="start">relative size = √(mask area / picture area)</text><g class="mark"><title>&lt;.05: 72</title><rect class="s1" x="20" y="70.0" width="40" height="170.0" rx="3"/></g><text class="t-val" x="40.0" y="64.0" text-anchor="middle">72</text><text class="t-tick" x="40.0" y="256.0" text-anchor="middle">&lt;.05</text><g class="mark"><title>.05-.1: 31</title><rect class="s1" x="70" y="166.8" width="40" height="73.2" rx="3"/></g><text class="t-val" x="90.0" y="160.8" text-anchor="middle">31</text><text class="t-tick" x="90.0" y="256.0" text-anchor="middle">.05-.1</text><g class="mark"><title>.1-.2: 17</title><rect class="s1" x="120" y="199.9" width="40" height="40.1" rx="3"/></g><text class="t-val" x="140.0" y="193.9" text-anchor="middle">17</text><text class="t-tick" x="140.0" y="256.0" text-anchor="middle">.1-.2</text><g class="mark"><title>.2-.3: 3</title><rect class="s1" x="170" y="232.9" width="40" height="7.1" rx="3"/></g><text class="t-val" x="190.0" y="226.9" text-anchor="middle">3</text><text class="t-tick" x="190.0" y="256.0" text-anchor="middle">.2-.3</text><g class="mark"><title>.3-.5: 4</title><rect class="s1" x="220" y="230.6" width="40" height="9.4" rx="3"/></g><text class="t-val" x="240.0" y="224.6" text-anchor="middle">4</text><text class="t-tick" x="240.0" y="256.0" text-anchor="middle">.3-.5</text><g class="mark"><title>.5-.75: 3</title><rect class="s1" x="270" y="232.9" width="40" height="7.1" rx="3"/></g><text class="t-val" x="290.0" y="226.9" text-anchor="middle">3</text><text class="t-tick" x="290.0" y="256.0" text-anchor="middle">.5-.75</text><g class="mark"><title>&gt;.75: 0</title><rect class="s1" x="320" y="240.0" width="40" height="1.5" rx="3"/></g><text class="t-val" x="340.0" y="234.0" text-anchor="middle">0</text><text class="t-tick" x="340.0" y="256.0" text-anchor="middle">&gt;.75</text><line class="axis" x1="16" y1="240" x2="370" y2="240"/><text class="t-note" x="420.0" y="52.0" text-anchor="start">concavity = 1 − area / convex hull area</text><g class="mark"><title>&lt;.1: 88</title><rect class="s3" x="420" y="70.0" width="40" height="170.0" rx="3"/></g><text class="t-val" x="440.0" y="64.0" text-anchor="middle">88</text><text class="t-tick" x="440.0" y="256.0" text-anchor="middle">&lt;.1</text><g class="mark"><title>.1-.2: 31</title><rect class="s3" x="470" y="180.1" width="40" height="59.9" rx="3"/></g><text class="t-val" x="490.0" y="174.1" text-anchor="middle">31</text><text class="t-tick" x="490.0" y="256.0" text-anchor="middle">.1-.2</text><g class="mark"><title>.2-.3: 3</title><rect class="s3" x="520" y="234.2" width="40" height="5.8" rx="3"/></g><text class="t-val" x="540.0" y="228.2" text-anchor="middle">3</text><text class="t-tick" x="540.0" y="256.0" text-anchor="middle">.2-.3</text><g class="mark"><title>.3-.4: 3</title><rect class="s3" x="570" y="234.2" width="40" height="5.8" rx="3"/></g><text class="t-val" x="590.0" y="228.2" text-anchor="middle">3</text><text class="t-tick" x="590.0" y="256.0" text-anchor="middle">.3-.4</text><g class="mark"><title>.4-.6: 5</title><rect class="s3" x="620" y="230.3" width="40" height="9.7" rx="3"/></g><text class="t-val" x="640.0" y="224.3" text-anchor="middle">5</text><text class="t-tick" x="640.0" y="256.0" text-anchor="middle">.4-.6</text><g class="mark"><title>&gt;.6: 0</title><rect class="s3" x="670" y="240.0" width="40" height="1.5" rx="3"/></g><text class="t-val" x="690.0" y="234.0" text-anchor="middle">0</text><text class="t-tick" x="690.0" y="256.0" text-anchor="middle">&gt;.6</text><line class="axis" x1="416" y1="240" x2="720" y2="240"/><text class="t-muted" x="20.0" y="284.0" text-anchor="start">Most masks are small and nearly convex, the same tendency as the SA-1B curves of Figure 6.</text></svg><figcaption>Our 130 final masks from two photos. Left: most masks are small, with a relative size under 0.1, as in the SA-1B curve of Figure 6. Right: most masks are almost convex, with a concavity under 0.1.</figcaption></figure>

Most of our masks are small: 103 of the 130 have a relative size under 0.1. That fits Figure 6, but two photos are too few for a real comparison. Most masks on the car are windows, wheels, hubcaps and marks on the road. The few concave masks are the cats with their legs out and the blanket around them. Two photos cannot show a distribution of masks per picture; for that, you need thousands of pictures.

> [!TAKEAWAYS] Key takeaways
> - **SA-1B is 11M licensed photos and 1.1B masks,** and every released mask is automatic. The masks that people drew were left out.
> - **The check:** professionals corrected about 50k masks. 94% of the pairs keep an IoU above 90%. Two people agree only at 85% to 91%.
> - **Small and everywhere.** SA-1B has more small masks than the others, and its masks reach further into the corners.
> - **Two measures:** relative size is the root of an area share, and concavity is the empty space inside a rubber band.
> - **Our 130 masks from two photos** show the same pattern: most are small and nearly convex.

## Check yourself

<details>
<summary>A mask fills 4% of a picture. What is its relative size?</summary>

$$\sqrt{0.04} = 0.2$$. A square mask of that size in a square picture has one fifth of its side length.

</details>

<details>
<summary>A 3 × 3 square has lost one corner pixel, and its hull then has an area of 8.5. What is the concavity?</summary>

The area is 8, so $$c = 1 - 8 / 8.5 = 0.059$$. It is almost convex.

</details>

<details>
<summary>Why is "94% above 90% IoU" perhaps a little too kind?</summary>

The professionals started from the mask of SAM. A person who edits a mask tends to keep what is already there.

</details>

## Try it yourself

Draw the letter C on squared paper and stretch a rubber band around it, or draw the band. Count the squares in the letter and in the band, and compute the concavity. Then do the same for the letter O, filled. Which letter would a lazy model find easier to draw?

**Next:** [Fair to whom?](sam-fairness.md) asks where the photos come from and whether SAM works equally well for different people.

