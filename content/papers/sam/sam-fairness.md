---
title: "Fair to Whom? Where SA-1B Comes From and Who It Serves"
description: "Almost half of the photos in COCO come from North America. We read the tables of the paper on countries, incomes and people, learn to read a confidence interval, and find one real gap."
part: 4.4
covers: "§6, Tables 1, 2 and 6, Figure 7, Appendix C, Appendix F"
date: 2026-10-17
tags: [sam, segmentation, datasets, data-engine, computer-vision]
---

A model learned to recognise kitchens from photos of large kitchens with a dishwasher. Then somebody shows it a room with one gas ring and a bucket. It has never seen such a kitchen, and nobody told its makers.

The team behind Segment Anything asked two questions about their own work. **Where in the world do the 11 million photos of the dataset SA-1B come from? And does the model SAM cut out every person equally well?** To answer the second one, you must know when a difference between two numbers is real.

## Responsible AI {§6}

> [!PAPER] · §6 · page 7
> [![The opening of Section 6: a Responsible AI analysis of fairness concerns and biases, of the geographic and income distribution of SA-1B and of SAM across protected attributes of people, with cards in §F](/img/papers/sam/p4-rai.png)](/img/papers/sam/p4-rai.png)
>
> **What it says:** the team investigates "potential fairness concerns and biases" in two ways: the "geographic and income distribution of SA-1B", and the "fairness of SAM across protected attributes of people". The appendix gives "dataset, data annotation, and model cards in §F".
>
> **What it means:**
>
> The two questions now get numbers. Where do the pictures come from? Does SAM work equally well for different people? A model trained mostly on pictures from rich countries may be weaker on streets, homes and objects from other places.
>
> A "protected attribute" is a property such as gender, age or skin colour, which must not decide how well a system works for a person.

## Where the pictures come from {§6}

> [!PAPER] · Figure 7 · page 7
> [![Figure 7: a world map coloured by image count per country, and a bar chart of the 50 countries with the most SA-1B images; Russia, Thailand and the USA lead](/img/papers/sam/p4-figure7.png)](/img/papers/sam/p4-figure7.png)
>
> **What it says:** "Most of the world's countries have more than 1000 images in SA-1B, and the three countries with the most images are from different parts of the world."
>
> **What it means:**
>
> On the bar chart, the first three bars are Russia, Thailand and the USA: Europe, Asia and North America. The bars fall fast after the first few countries, and the map shows grey and light countries in Africa and Central Asia. "More than 1000 images" is a low bar for a dataset of 11 million.

The pictures have no GPS tags, so how does the team know the country? Appendix C explains:

> [!PAPER] · §C · page 18
> [![Appendix C: SA-1B images are not geo-tagged; a caption gives the place; a named entity recognition model extracts locations; Georgia is an example of an ambiguity; the inferred locations are not released](/img/papers/sam/p4-c-geo.png)](/img/papers/sam/p4-c-geo.png)
>
> **What it says:** the images "are not geo-tagged", but each has a "caption describing its contents and where it was taken". A "named entity recognition model" finds place names in the caption. There are ambiguities, for example "Georgia". The team does "not release the inferred locations".
>
> **What it means:**
>
> A named entity recognition model reads a sentence and marks the names in it: people, places, companies. From "Sunset over the old port of Lisbon", it pulls "Lisbon", and a lookup maps Lisbon to Portugal. "Georgia" can be a country or a state of the USA, so some pictures land in the wrong country. The numbers of Figure 7 are estimates, which is why the caption says "Estimated".

> [!PAPER] · Table 1 · page 7
> [![Table 1 of the paper: for each region and income group, the number of countries, SA-1B images and masks, and the percentage of images in SA-1B, COCO and Open Images](/img/papers/sam/p4-table1.png)](/img/papers/sam/p4-table1.png)
>
> [![The Geographic and income representation paragraph: SA-1B has a substantially higher share in Europe, Asia and Oceania and middle income countries; all datasets underrepresent Africa and low income countries; every region has at least 28 million masks; 94 to 108 masks per image in every group](/img/papers/sam/p4-geo.png)](/img/papers/sam/p4-geo.png)
>
> **What it says:** SA-1B has "a substantially higher percentage of images in Europe and Asia & Oceania as well as in middle income countries". "All datasets underrepresent Africa as well as low income countries." Every region has "at least 28 million masks". The masks per image are "fairly consistent across region and income (94-108 per image)".
>
> **What it means:**
>
> Read the last three columns of the table. In COCO and Open Images, almost half of all pictures come from North America: 48.3% and 42.8%. In SA-1B, North America has 7.7%, and Asia and Oceania have 36.2%. So the weight moves away from North America. But SA-1B has a centre of its own: Europe gives 49.8% of its pictures.
>
> But look at the bottom row. "Income" is the World Bank group of the *country*, not the income of the people in the photo. Low income countries give 0.9% of the pictures in SA-1B. That is better than 0.4% and 0.5%, but still tiny. The paper says this plainly: "all datasets underrepresent Africa as well as low income countries".
>
> The 28 million masks of Africa are the size argument. A small share of a huge dataset is still large: 28 million masks are 10 times all the masks of Open Images.

<figure class="fig"><svg viewBox="0 0 780 416" role="img" aria-label="Share of images by region. SA-1B: Africa 2.8, Asia and Oceania 36.2, Europe 49.8, Latin America 3.5, North America 7.7 percent. COCO and Open Images have 48.3 and 42.8 percent from North America."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Share of images from each region (Table 1 of the paper)</text><line class="grid" x1="190.0" y1="40.0" x2="190.0" y2="360.0"/><text class="t-tick" x="190.0" y="376.0" text-anchor="middle">0%</text><line class="grid" x1="294.0" y1="40.0" x2="294.0" y2="360.0"/><text class="t-tick" x="294.0" y="376.0" text-anchor="middle">10%</text><line class="grid" x1="398.0" y1="40.0" x2="398.0" y2="360.0"/><text class="t-tick" x="398.0" y="376.0" text-anchor="middle">20%</text><line class="grid" x1="502.0" y1="40.0" x2="502.0" y2="360.0"/><text class="t-tick" x="502.0" y="376.0" text-anchor="middle">30%</text><line class="grid" x1="606.0" y1="40.0" x2="606.0" y2="360.0"/><text class="t-tick" x="606.0" y="376.0" text-anchor="middle">40%</text><line class="grid" x1="710.0" y1="40.0" x2="710.0" y2="360.0"/><text class="t-tick" x="710.0" y="376.0" text-anchor="middle">50%</text><text class="t-tick" x="180.0" y="74.0" text-anchor="end">Africa</text><g class="mark"><title>Africa, SA-1B: 2.8%</title><rect class="s1" x="190" y="44" width="29.1" height="15" rx="3"/></g><text class="t-tick" x="225.1" y="56.0" text-anchor="start">2.8%</text><g class="mark"><title>Africa, COCO: 3.0%</title><rect class="s2" x="190" y="62" width="31.2" height="15" rx="3"/></g><text class="t-tick" x="227.2" y="74.0" text-anchor="start">3.0%</text><g class="mark"><title>Africa, Open Images: 1.7%</title><rect class="s4" x="190" y="80" width="17.7" height="15" rx="3"/></g><text class="t-tick" x="213.7" y="92.0" text-anchor="start">1.7%</text><text class="t-tick" x="180.0" y="138.0" text-anchor="end">Asia &amp; Oceania</text><g class="mark"><title>Asia &amp; Oceania, SA-1B: 36.2%</title><rect class="s1" x="190" y="108" width="376.5" height="15" rx="3"/></g><text class="t-tick" x="572.5" y="120.0" text-anchor="start">36.2%</text><g class="mark"><title>Asia &amp; Oceania, COCO: 11.4%</title><rect class="s2" x="190" y="126" width="118.6" height="15" rx="3"/></g><text class="t-tick" x="314.6" y="138.0" text-anchor="start">11.4%</text><g class="mark"><title>Asia &amp; Oceania, Open Images: 14.3%</title><rect class="s4" x="190" y="144" width="148.7" height="15" rx="3"/></g><text class="t-tick" x="344.7" y="156.0" text-anchor="start">14.3%</text><text class="t-tick" x="180.0" y="202.0" text-anchor="end">Europe</text><g class="mark"><title>Europe, SA-1B: 49.8%</title><rect class="s1" x="190" y="172" width="517.9" height="15" rx="3"/></g><text class="t-tick" x="713.9" y="184.0" text-anchor="start">49.8%</text><g class="mark"><title>Europe, COCO: 34.2%</title><rect class="s2" x="190" y="190" width="355.7" height="15" rx="3"/></g><text class="t-tick" x="551.7" y="202.0" text-anchor="start">34.2%</text><g class="mark"><title>Europe, Open Images: 36.2%</title><rect class="s4" x="190" y="208" width="376.5" height="15" rx="3"/></g><text class="t-tick" x="572.5" y="220.0" text-anchor="start">36.2%</text><text class="t-tick" x="180.0" y="266.0" text-anchor="end">Latin America &amp; Carib.</text><g class="mark"><title>Latin America &amp; Carib., SA-1B: 3.5%</title><rect class="s1" x="190" y="236" width="36.4" height="15" rx="3"/></g><text class="t-tick" x="232.4" y="248.0" text-anchor="start">3.5%</text><g class="mark"><title>Latin America &amp; Carib., COCO: 3.1%</title><rect class="s2" x="190" y="254" width="32.2" height="15" rx="3"/></g><text class="t-tick" x="228.2" y="266.0" text-anchor="start">3.1%</text><g class="mark"><title>Latin America &amp; Carib., Open Images: 5.0%</title><rect class="s4" x="190" y="272" width="52.0" height="15" rx="3"/></g><text class="t-tick" x="248.0" y="284.0" text-anchor="start">5.0%</text><text class="t-tick" x="180.0" y="330.0" text-anchor="end">North America</text><g class="mark"><title>North America, SA-1B: 7.7%</title><rect class="s1" x="190" y="300" width="80.1" height="15" rx="3"/></g><text class="t-tick" x="276.1" y="312.0" text-anchor="start">7.7%</text><g class="mark"><title>North America, COCO: 48.3%</title><rect class="s2" x="190" y="318" width="502.3" height="15" rx="3"/></g><text class="t-tick" x="698.3" y="330.0" text-anchor="start">48.3%</text><g class="mark"><title>North America, Open Images: 42.8%</title><rect class="s4" x="190" y="336" width="445.1" height="15" rx="3"/></g><text class="t-tick" x="641.1" y="348.0" text-anchor="start">42.8%</text><rect class="s1" x="190" y="393" width="10" height="10" rx="2"/><text class="t-tick" x="206.0" y="402.0" text-anchor="start">SA-1B</text><rect class="s2" x="263.0" y="393" width="10" height="10" rx="2"/><text class="t-tick" x="279.0" y="402.0" text-anchor="start">COCO</text><rect class="s4" x="329.0" y="393" width="10" height="10" rx="2"/><text class="t-tick" x="345.0" y="402.0" text-anchor="start">Open Images</text></svg><figcaption>The share of images from each region, from Table 1. COCO and Open Images draw almost half of their pictures from North America. SA-1B draws half from Europe and a third from Asia and Oceania. Africa stays under 5% in all three, and Latin America at 5% or less.</figcaption></figure>

The paper does not print the masks per image of each group, only the range "94-108". We can compute it from the table:

```text
Table 1: masks per image in each group = #masks / #images
  Africa                      28M /  0.3M =   93.3;  share of SA-1B images  2.8%  COCO  3.0%  Open Images  1.7%
  Asia & Oceania             423M /  3.9M =  108.5;  share of SA-1B images 36.2%  COCO 11.4%  Open Images 14.3%
  Europe                     540M /  5.4M =  100.0;  share of SA-1B images 49.8%  COCO 34.2%  Open Images 36.2%
  Latin America & Carib.      36M / 0.38M =   94.7;  share of SA-1B images  3.5%  COCO  3.1%  Open Images  5.0%
  North America               80M / 0.83M =   96.4;  share of SA-1B images  7.7%  COCO 48.3%  Open Images 42.8%
  high income                598M /  5.8M =  103.1;  share of SA-1B images 54.0%  COCO 89.1%  Open Images 87.5%
  middle income              499M /  4.9M =  101.8;  share of SA-1B images 45.0%  COCO 10.5%  Open Images 12.0%
  low income                 9.4M /  0.1M =   94.0;  share of SA-1B images  0.9%  COCO  0.4%  Open Images  0.5%
```

From the rounded table, Africa gives 93.3 masks per image, just under the paper's 94; the exact counts are not printed. The point stands: the engine draws about as many masks on a picture from Lagos as on a picture from Paris. It treats every picture the same way, because no person decides what to label.

The other two columns are estimates as well. COCO and Open Images do not store places either, so the team asked the photo site Flickr. It knew the place for only 24% of the COCO training pictures and for 18% of those of Open Images. The paper warns that this sample "may not fully match the full dataset distribution".

## Does SAM work equally well for different people? {§6}

> [!PAPER] · §6 · page 8
> [![The Fairness in segmenting people paragraph: performance discrepancy across perceived gender presentation, age group and skin tone, with MIAP and a proprietary dataset, 1 and 3 random points; SAM performs similarly across groups; no significant difference by Fitzpatrick skin type; biases may arise in larger systems; a bias for clothing](/img/papers/sam/p4-fairness.png)](/img/papers/sam/p4-fairness.png)
>
> **What it says:** the team measures the "performance discrepancy" of SAM "across perceived gender presentation, perceived age group, and perceived skin tone". The test is simulated interactive segmentation with "random sampling of 1 and 3 points". "SAM performs similarly across groups." For skin tone, measured on the "Fitzpatrick skin type [36]" scale, they "do not find a significant difference". They add that "biases may arise when SAM is used as a component in larger systems", and in Appendix C they find an "indication of bias across perceived gender presentation".
>
> **What it means:**
>
> The photos are not from SA-1B. The tests for gender presentation and age use labels of people in Open Images. The test for skin tone uses a private dataset with six types, from 1 (lightest) to 6 (darkest).
>
> The test is a click game. Take a photo with a person and the person's true mask. Click one random point on the person, and compute the IoU of SAM's mask with the true mask. For the test with three points, each new click goes to a place where SAM's last mask was wrong. Average the IoU over all people of one group, and compare the groups.
>
> The word "perceived" matters. Nobody asked the people in the photos about their gender, age or skin type. Annotators judged from the picture. So the groups describe how a person looks, not who the person is.

> [!DEFINITION] mIoU (mean IoU)
> The average of the IoU over many masks. Each prediction gets its IoU with the true mask, and the mIoU is the mean of these numbers. Table 2 gives it in percent: 54.4 means an average IoU of 0.544.

> [!DEFINITION] Confidence interval
> A range around a measured average that shows how sure the measurement is. Take a 95% interval of 54.4 ± 1.7. It runs from 52.7 to 56.1. If you repeat the study many times, about 95% of such intervals hold the true average. Two intervals that do not touch are a strong sign of a real difference. If they overlap a little, the groups can still differ: you must then compute the interval of the *difference*.

> [!PAPER] · Table 2 · page 8
> [![Table 2: mIoU at 1 point and 3 points with 95% confidence intervals, for perceived gender presentation, perceived age group and perceived skin tone 1 to 6; all intervals overlap within each group except older versus middle](/img/papers/sam/p4-table2.png)](/img/papers/sam/p4-table2.png)
>
> **What it says:** "Within each grouping, all confidence intervals overlap except older *vs.* middle."
>
> **What it means:**
>
> With one point, SAM scores between 51.5 and 56.7 for every group except the older group. The numbers are low because one point on a person is very ambiguous. The shirt, the face and the whole person are all valid answers, and the test knows only one. With three points, all groups reach 90 to 93.
>
> The one difference favours a group that datasets usually under-represent: older people get 62.9, middle-aged people 54.5. But the interval of the older group is wide, ±6.7, because the sample is small. The six skin types also differ a little in the averages, but every pair of intervals overlaps.

Our script checked the overlaps from the published numbers:

```text
Tables 2 and 6: 95% confidence intervals (mean +- half-width), 1 point
  people   older     [56.2, 69.6]  middle    [53.2, 55.8]  -> disjoint
  people   feminine  [52.7, 56.1]  masculine [54.0, 57.4]  -> overlap
  clothing feminine  [75.2, 77.4]  masculine [79.8, 82.2]  -> disjoint
  clothing older     [78.1, 85.7]  middle    [77.4, 79.0]  -> overlap
```

The clothing rows come from Appendix C, and they show a clear gap:

> [!PAPER] · §C · page 19
> [![Table 6: SAM's mIoU segmenting clothing by perceived gender presentation and age group; the intervals for gender are disjoint, with masculine higher](/img/papers/sam/p4-table6.png)](/img/papers/sam/p4-table6.png)
>
> [![Appendix C, fairness in segmenting clothing: 6.5k masks from Open Images, SAM is better at segmenting clothing on people who present predominantly masculine, with disjoint 95% intervals; the gap closes with 3 points; there is a bias with a one point prompt](/img/papers/sam/p4-c-clothing.png)](/img/papers/sam/p4-c-clothing.png)
>
> **What it says:** on "6.5k ground truth masks" of clothing, SAM is "better at segmenting clothing on those who present predominantly masculine, with disjoint 95% confidence intervals". "The gap closes when moving from 1 to 3 point evaluation." The conclusion: "there is a bias when segmenting clothing" with a one-point prompt.
>
> **What it means:**
>
> With one click, clothing on masculine-presenting people gets 81.0, and on feminine-presenting people 76.3. The intervals do not touch, so this is very unlikely to be noise. The paper does not explain the cause. One guess is that clothing styles differ, for example in layers and in the borders between garments, which make one click more ambiguous.
>
> The difference shrinks with more information. With three clicks, it is 92.3 against 90.7. The paper says that the gap "closes", but the intervals still do not touch: 91.9 to 92.7 against 90.2 to 91.2. In an interactive tool, a user adds clicks until the mask is right, so the gap matters less. In an automatic system that uses one click, it matters more. That is the warning of Section 6 about "larger systems".

<figure class="fig"><svg viewBox="0 0 780 488" role="img" aria-label="Mean IoU with one point and 95 percent confidence intervals, from Tables 2 and 6. For people, only older (62.9 plus or minus 6.7) and middle age (54.5 plus or minus 1.3) do not overlap. For clothing, feminine (76.3 plus or minus 1.1) and masculine (81.0 plus or minus 1.2) do not overlap."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">mIoU with 1 point and its 95% confidence interval (Tables 2 and 6)</text><text class="t-tick" x="230.0" y="454.0" text-anchor="middle">45</text><text class="t-tick" x="283.3" y="454.0" text-anchor="middle">50</text><text class="t-tick" x="336.7" y="454.0" text-anchor="middle">55</text><text class="t-tick" x="390.0" y="454.0" text-anchor="middle">60</text><text class="t-tick" x="443.3" y="454.0" text-anchor="middle">65</text><text class="t-tick" x="496.7" y="454.0" text-anchor="middle">70</text><text class="t-tick" x="550.0" y="454.0" text-anchor="middle">75</text><text class="t-tick" x="603.3" y="454.0" text-anchor="middle">80</text><text class="t-tick" x="656.7" y="454.0" text-anchor="middle">85</text><text class="t-tick" x="710.0" y="454.0" text-anchor="middle">90</text><line class="grid" x1="230.0" y1="40.0" x2="230.0" y2="438.0"/><line class="grid" x1="283.3" y1="40.0" x2="283.3" y2="438.0"/><line class="grid" x1="336.7" y1="40.0" x2="336.7" y2="438.0"/><line class="grid" x1="390.0" y1="40.0" x2="390.0" y2="438.0"/><line class="grid" x1="443.3" y1="40.0" x2="443.3" y2="438.0"/><line class="grid" x1="496.7" y1="40.0" x2="496.7" y2="438.0"/><line class="grid" x1="550.0" y1="40.0" x2="550.0" y2="438.0"/><line class="grid" x1="603.3" y1="40.0" x2="603.3" y2="438.0"/><line class="grid" x1="656.7" y1="40.0" x2="656.7" y2="438.0"/><line class="grid" x1="710.0" y1="40.0" x2="710.0" y2="438.0"/><text class="t-note" x="20.0" y="56.0" text-anchor="start">segmenting people</text><text class="t-tick" x="218.0" y="78.0" text-anchor="end">feminine</text><line class="edge-1" x1="312.1" y1="74.0" x2="348.4" y2="74.0"/><line class="edge-1" x1="312.1" y1="69.0" x2="312.1" y2="79.0"/><line class="edge-1" x1="348.4" y1="69.0" x2="348.4" y2="79.0"/><g class="mark"><title>people, feminine: 54.4 ± 1.7</title><circle class="s1 ring" cx="330.3" cy="74" r="5"/></g><text class="t-tick" x="356.4" y="78.0" text-anchor="start">54.4 ± 1.7</text><text class="t-tick" x="218.0" y="100.0" text-anchor="end">masculine</text><line class="edge-1" x1="326.0" y1="96.0" x2="362.3" y2="96.0"/><line class="edge-1" x1="326.0" y1="91.0" x2="326.0" y2="101.0"/><line class="edge-1" x1="362.3" y1="91.0" x2="362.3" y2="101.0"/><g class="mark"><title>people, masculine: 55.7 ± 1.7</title><circle class="s1 ring" cx="344.1" cy="96" r="5"/></g><text class="t-tick" x="370.3" y="100.0" text-anchor="start">55.7 ± 1.7</text><text class="t-tick t-strong" x="218.0" y="122.0" text-anchor="end">older</text><line class="edge-2" x1="349.5" y1="118.0" x2="492.4" y2="118.0"/><line class="edge-2" x1="349.5" y1="113.0" x2="349.5" y2="123.0"/><line class="edge-2" x1="492.4" y1="113.0" x2="492.4" y2="123.0"/><g class="mark"><title>people, older: 62.9 ± 6.7</title><circle class="s2 ring" cx="420.9" cy="118" r="5"/></g><text class="t-tick" x="500.4" y="122.0" text-anchor="start">62.9 ± 6.7</text><text class="t-tick t-strong" x="218.0" y="144.0" text-anchor="end">middle</text><line class="edge-2" x1="317.5" y1="140.0" x2="345.2" y2="140.0"/><line class="edge-2" x1="317.5" y1="135.0" x2="317.5" y2="145.0"/><line class="edge-2" x1="345.2" y1="135.0" x2="345.2" y2="145.0"/><g class="mark"><title>people, middle: 54.5 ± 1.3</title><circle class="s2 ring" cx="331.3" cy="140" r="5"/></g><text class="t-tick" x="353.2" y="144.0" text-anchor="start">54.5 ± 1.3</text><text class="t-tick" x="218.0" y="166.0" text-anchor="end">young</text><line class="edge-1" x1="304.7" y1="162.0" x2="351.6" y2="162.0"/><line class="edge-1" x1="304.7" y1="157.0" x2="304.7" y2="167.0"/><line class="edge-1" x1="351.6" y1="157.0" x2="351.6" y2="167.0"/><g class="mark"><title>people, young: 54.2 ± 2.2</title><circle class="s1 ring" cx="328.1" cy="162" r="5"/></g><text class="t-tick" x="359.6" y="166.0" text-anchor="start">54.2 ± 2.2</text><text class="t-tick" x="218.0" y="188.0" text-anchor="end">skin 1</text><line class="edge-1" x1="290.8" y1="184.0" x2="337.7" y2="184.0"/><line class="edge-1" x1="290.8" y1="179.0" x2="290.8" y2="189.0"/><line class="edge-1" x1="337.7" y1="179.0" x2="337.7" y2="189.0"/><g class="mark"><title>people, skin 1: 52.9 ± 2.2</title><circle class="s1 ring" cx="314.3" cy="184" r="5"/></g><text class="t-tick" x="345.7" y="188.0" text-anchor="start">52.9 ± 2.2</text><text class="t-tick" x="218.0" y="210.0" text-anchor="end">skin 2</text><line class="edge-1" x1="284.4" y1="206.0" x2="314.3" y2="206.0"/><line class="edge-1" x1="284.4" y1="201.0" x2="284.4" y2="211.0"/><line class="edge-1" x1="314.3" y1="201.0" x2="314.3" y2="211.0"/><g class="mark"><title>people, skin 2: 51.5 ± 1.4</title><circle class="s1 ring" cx="299.3" cy="206" r="5"/></g><text class="t-tick" x="322.3" y="210.0" text-anchor="start">51.5 ± 1.4</text><text class="t-tick" x="218.0" y="232.0" text-anchor="end">skin 3</text><line class="edge-1" x1="286.5" y1="228.0" x2="327.1" y2="228.0"/><line class="edge-1" x1="286.5" y1="223.0" x2="286.5" y2="233.0"/><line class="edge-1" x1="327.1" y1="223.0" x2="327.1" y2="233.0"/><g class="mark"><title>people, skin 3: 52.2 ± 1.9</title><circle class="s1 ring" cx="306.8" cy="228" r="5"/></g><text class="t-tick" x="335.1" y="232.0" text-anchor="start">52.2 ± 1.9</text><text class="t-tick" x="218.0" y="254.0" text-anchor="end">skin 4</text><line class="edge-1" x1="270.5" y1="250.0" x2="328.1" y2="250.0"/><line class="edge-1" x1="270.5" y1="245.0" x2="270.5" y2="255.0"/><line class="edge-1" x1="328.1" y1="245.0" x2="328.1" y2="255.0"/><g class="mark"><title>people, skin 4: 51.5 ± 2.7</title><circle class="s1 ring" cx="299.3" cy="250" r="5"/></g><text class="t-tick" x="336.1" y="254.0" text-anchor="start">51.5 ± 2.7</text><text class="t-tick" x="218.0" y="276.0" text-anchor="end">skin 5</text><line class="edge-1" x1="264.1" y1="272.0" x2="353.7" y2="272.0"/><line class="edge-1" x1="264.1" y1="267.0" x2="264.1" y2="277.0"/><line class="edge-1" x1="353.7" y1="267.0" x2="353.7" y2="277.0"/><g class="mark"><title>people, skin 5: 52.4 ± 4.2</title><circle class="s1 ring" cx="308.9" cy="272" r="5"/></g><text class="t-tick" x="361.7" y="276.0" text-anchor="start">52.4 ± 4.2</text><text class="t-tick" x="218.0" y="298.0" text-anchor="end">skin 6</text><line class="edge-1" x1="287.6" y1="294.0" x2="422.0" y2="294.0"/><line class="edge-1" x1="287.6" y1="289.0" x2="287.6" y2="299.0"/><line class="edge-1" x1="422.0" y1="289.0" x2="422.0" y2="299.0"/><g class="mark"><title>people, skin 6: 56.7 ± 6.3</title><circle class="s1 ring" cx="354.8" cy="294" r="5"/></g><text class="t-tick" x="430.0" y="298.0" text-anchor="start">56.7 ± 6.3</text><text class="t-note" x="20.0" y="320.0" text-anchor="start">segmenting clothing (Appendix C)</text><text class="t-tick t-strong" x="218.0" y="342.0" text-anchor="end">feminine</text><line class="edge-2" x1="552.1" y1="338.0" x2="575.6" y2="338.0"/><line class="edge-2" x1="552.1" y1="333.0" x2="552.1" y2="343.0"/><line class="edge-2" x1="575.6" y1="333.0" x2="575.6" y2="343.0"/><g class="mark"><title>clothing, feminine: 76.3 ± 1.1</title><circle class="s2 ring" cx="563.9" cy="338" r="5"/></g><text class="t-tick" x="583.6" y="342.0" text-anchor="start">76.3 ± 1.1</text><text class="t-tick t-strong" x="218.0" y="364.0" text-anchor="end">masculine</text><line class="edge-2" x1="601.2" y1="360.0" x2="626.8" y2="360.0"/><line class="edge-2" x1="601.2" y1="355.0" x2="601.2" y2="365.0"/><line class="edge-2" x1="626.8" y1="355.0" x2="626.8" y2="365.0"/><g class="mark"><title>clothing, masculine: 81.0 ± 1.2</title><circle class="s2 ring" cx="614.0" cy="360" r="5"/></g><text class="t-tick" x="634.8" y="364.0" text-anchor="start">81.0 ± 1.2</text><text class="t-tick" x="218.0" y="386.0" text-anchor="end">older</text><line class="edge-1" x1="583.1" y1="382.0" x2="664.1" y2="382.0"/><line class="edge-1" x1="583.1" y1="377.0" x2="583.1" y2="387.0"/><line class="edge-1" x1="664.1" y1="377.0" x2="664.1" y2="387.0"/><g class="mark"><title>clothing, older: 81.9 ± 3.8</title><circle class="s1 ring" cx="623.6" cy="382" r="5"/></g><text class="t-tick" x="672.1" y="386.0" text-anchor="start">81.9 ± 3.8</text><text class="t-tick" x="218.0" y="408.0" text-anchor="end">middle</text><line class="edge-1" x1="575.6" y1="404.0" x2="592.7" y2="404.0"/><line class="edge-1" x1="575.6" y1="399.0" x2="575.6" y2="409.0"/><line class="edge-1" x1="592.7" y1="399.0" x2="592.7" y2="409.0"/><g class="mark"><title>clothing, middle: 78.2 ± 0.8</title><circle class="s1 ring" cx="584.1" cy="404" r="5"/></g><text class="t-tick" x="600.7" y="408.0" text-anchor="start">78.2 ± 0.8</text><text class="t-tick" x="218.0" y="430.0" text-anchor="end">young</text><line class="edge-1" x1="545.7" y1="426.0" x2="603.3" y2="426.0"/><line class="edge-1" x1="545.7" y1="421.0" x2="545.7" y2="431.0"/><line class="edge-1" x1="603.3" y1="421.0" x2="603.3" y2="431.0"/><g class="mark"><title>clothing, young: 77.3 ± 2.7</title><circle class="s1 ring" cx="574.5" cy="426" r="5"/></g><text class="t-tick" x="611.3" y="430.0" text-anchor="start">77.3 ± 2.7</text><text class="t-muted" x="470.0" y="474.0" text-anchor="middle">mIoU (%) with one random point; orange: the pairs whose intervals do not overlap</text></svg><figcaption>Mean IoU with one point and its 95% confidence interval, from Tables 2 and 6. For people, only older and middle age do not overlap. For clothing, feminine (76.3 ± 1.1) and masculine (81.0 ± 1.2) do not overlap: the one bias that the paper reports.</figcaption></figure>

```text
  clothing, gender: gap 81.0 - 76.3 = 4.7 points at 1 point; 92.3 - 90.7 = 1.6 at 3 points; 3-point intervals [90.2, 91.2] and [91.9, 92.7]
```

Our run cannot test fairness: it would need photos of many people with true masks and group labels. The numbers above are the paper's, and our script only checks the arithmetic.

Appendix F closes the paper's account of the data with three standard documents. They are a dataset card for SA-1B, an annotation card for stages 1 and 2, and a model card for SAM. They answer fixed questions, such as who made the data, what it contains and what it should not be used for. Two answers matter here. The released masks have "no categories or text", and the masks that people drew in stages 1 and 2 "will not be released".

> [!TAKEAWAYS] Key takeaways
> - **Fairer, not fair.** North America gives 48.3% of the COCO pictures and 7.7% of the SA-1B pictures. Low income countries still give only 0.9%.
> - **The places are estimates,** from captions for SA-1B and from Flickr for a part of the other two sets.
> - **The groups get similar numbers of masks:** on average, 94 to 108 for each picture. Single pictures differ much more.
> - **People:** for one click, the intervals of all groups overlap, except older against middle-aged people (62.9 against 54.5).
> - **Clothing shows one real gap:** 81.0 for people who look masculine against 76.3 for people who look feminine. With three clicks, it shrinks to 1.6 points.

## Check yourself

<details>
<summary>Group A scores 70 ± 3 and group B 75 ± 3. Can this test tell the two apart?</summary>

Maybe. The ranges are 67 to 73 and 72 to 78, and they overlap a little. But the interval of the *difference* is $$5 \pm \sqrt{3^2 + 3^2} = 5 \pm 4.2$$, if the two samples are independent. It runs from 0.8 to 9.2 and does not hold 0. So there is a sign of a difference.

</details>

<details>
<summary>Africa gives only 2.8% of the pictures. Why does the paper still call its 28 million masks a lot?</summary>

SA-1B is so large that a small share is still large. 28 million masks are about 10 times all the masks of Open Images.

</details>

<details>
<summary>Why does the gap for clothing matter more in an automatic system?</summary>

A person adds clicks until the mask is right, and with three clicks the gap is small. A system with one click per object keeps the full gap.

</details>

## Try it yourself

Compute the masks per picture for North America from Table 1 (80 million masks on 0.83 million pictures). Then look at the last ten photos that you took. In how many could a stranger guess the country? This is what a caption had to do for SA-1B.

**Next:** [The zero-shot experiments](part-5-zero-shot-experiments.md) test SAM on 23 datasets that it never saw.

<details>
<summary>Run it yourself</summary>

The script [`code/papers/sam/sam_part4.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part4.py) rebuilds the fully automatic stage by hand. It makes the grid and the three masks of each point and computes the two scores. Then it applies the three filters, greedy NMS, the 20 crops and the clean-up. It checks the result against `pipeline("mask-generation")` and draws the rejected masks.

It also computes the Section 5 statistics on our two photos and works out the numbers of Tables 1, 2 and 6. Every number of this part is in `results/part4.json` and `results/part4_stdout.txt`. The script downloads the car photo from the Hugging Face Hub; it does not download SA-1B.

```bash
pip install torch torchvision transformers datasets pillow opencv-python
python sam_part4.py        # uses facebook/sam-vit-huge
```

<figure><img src="/img/papers/sam/part4-run.png" alt="Terminal output of sam_part4.py: the stability score by hand, the funnel of the cat photo from 3,072 candidates to 23 masks, the three masks of one grid point, the duplicates, the comparison with the pipeline, and the car photo with crops" loading="lazy" /><figcaption>The first part of the output of sam_part4.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[Segment Anything](https://arxiv.org/abs/2304.02643) (ICCV 2023) · [code and weights](https://github.com/facebookresearch/segment-anything) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/sam)

