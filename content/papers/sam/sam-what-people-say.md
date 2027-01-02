---
title: "What People Say: Judging a Mask With No Answer Sheet"
description: "The automatic score says SAM loses on paintings. People say it wins. We read the human study of the paper, its rules and its numbers, and learn when to trust which judge."
part: 5.3
covers: "§7.1 (Human study), Figure 9b, Appendix E"
date: 2026-10-17
tags: [sam, segmentation, evaluation, zero-shot, computer-vision]
---

Two judges look at the same dive. One has a photo of the perfect dive and measures the difference in centimetres. The other has watched ten thousand dives and gives a mark. They do not always agree.

The masks of SAM have two such judges. The first is the **IoU**, the overlap with a reference mask that somebody drew. The second is a person who sees the photo, the click and the mask, and no reference. On some datasets, the first judge says that SAM loses, and the second says that it wins. **Which judge is right, and how do you run a human test that deserves trust?**

## The human study {§7.1}

> [!PAPER] · §7.1 · page 9
> [![The human study paragraph of 7.1, first part: annotators rate SAM's masks substantially higher than RITM, and single-output SAM consistently lower](/img/papers/sam/p5-71-human-a.png)](/img/papers/sam/p5-71-human-a.png)
>
> [![The human study paragraph, second part: SAM's mean ratings fall between 7 and 9, and on DRAM and IBD SAM gets higher ratings although it is worse on automatic metrics](/img/papers/sam/p5-71-human-b.png)](/img/papers/sam/p5-71-human-b.png)
>
> **What it says:** annotators rate SAM's masks "substantially higher than the strongest baseline, RITM". A version of SAM with a "single output mask has consistently lower ratings, though still higher than RITM". SAM's means "fall between 7 and 9". On "DRAM and IBD", where SAM loses on mIoU, "it receives consistently higher ratings in the human study".
>
> **What it means:**
>
> A rating of 7 to 9 means "the object is identifiable and errors are small and rare" in the guidelines. So a person looking at SAM's mask usually sees a good mask of a real object.
>
> The single-output version is a SAM that does not know about ambiguity: one mask token and no best-of-three training. It has to blend the possible answers, and people notice. Its masks get lower ratings than SAM's on every dataset in panel (b).
>
> DRAM and IBD are the most telling. On paintings (DRAM) and drone pictures (IBD), mIoU says that RITM is better. People say that SAM is better. The likely reason is that the measure with a reference mask punishes valid answers that differ from the reference.

> [!DEFINITION] Human study and rating scale
> An experiment in which people judge the outputs of models. Here each annotator sees a picture, the prompt and one mask, and gives a score from 1 to 10. The score does not use a reference mask, so a valid mask of a different object is not punished.

Appendix E explains why the team paid for this study, and how they ran it:

> [!PAPER] · §E · page 23
> [![Appendix E, first paragraph: IoU with ground truth has two limitations: a model may be penalized for a valid mask of a different object, and ground truth masks may include biases that an in-domain model can learn](/img/papers/sam/p5-e-purpose.png)](/img/papers/sam/p5-e-purpose.png)
>
> **What it says:** IoU has "two limitations". A model may be "strongly penalized for returning a valid mask of a different object". And "ground truth masks may include various biases", so a model trained on the same dataset can "obtain a higher IoU without necessarily producing better masks".
>
> **What it means:**
>
> The first limitation is ambiguity. The second is subtler. Every dataset has habits: some annotators trace edges loosely, some never cut holes, some include the hidden part of an object. A model that trained on that dataset learns its habits and copies them. It gets a higher IoU because it agrees with the habits, not because its masks are better.
>
> SAM never saw these datasets, so it cannot learn their habits. Human ratings do not reward the habits. So this is a fairer test for a zero-shot model, although a mark from a person is never exact.

> [!PAPER] · §E · page 23
> [![Appendix E, Methodology, first lines: masks are shown to professional annotators](/img/papers/sam/p5-e-method-a.png)](/img/papers/sam/p5-e-method-a.png)
>
> [![Appendix E, Methodology, continued: three questions about valid object, clean boundary and match with the input, and the meaning of each score from 1 to 10](/img/papers/sam/p5-e-method-b.png)](/img/papers/sam/p5-e-method-b.png)
>
> [![Appendix E: the standard deviation over five annotators was 0.83, each job had a single annotator, and a job took 90 seconds on average](/img/papers/sam/p5-e-jobs.png)](/img/papers/sam/p5-e-jobs.png)
>
> **What it says:** "professional annotators" answer three questions: "Does the mask correspond to a valid object? Does the mask have a clean boundary? Does the mask correspond to the input?" "A score of 1 indicates a mask that corresponds to no object at all", 2 to 4 means huge errors, 5 to 6 "mostly sensible" with significant errors, 7 to 9 "only minor boundary errors", and "a score of 10 is for masks with no visible errors". With five annotators per job, "the average standard deviation in score over the five annotators was 0.83". After that, each job had "only a single annotator", and a job took "90 seconds" on average.
>
> **What it means:**
>
> The three questions separate three kinds of failure. A mask can show nothing, it can have a ragged edge, or it can be a good mask of the wrong thing. The scale then gives each band a written meaning, so that two annotators mean the same thing by "7".
>
> The 0.83 is the check on that. Five people rated the same mask. Their marks had a standard deviation, the usual distance from their mean, of 0.83 on average. The team found that consistent enough to use one rater for each mask.
>
> The team then rated 1,000 masks per dataset for each of four sources: RITM, single-output SAM, SAM and the ground truth. That is 4,000 ratings per dataset, at 90 seconds each.

Figure 18 in the appendix gives the mean ratings for each dataset. We drew them in one chart:

<figure class="fig"><svg viewBox="0 0 780 360" role="img" aria-label="Mean mask ratings from the human study of the paper, for 7 datasets. RITM gets between 4.9 and 7.1. SAM gets between 7.1 and 8.6. The masks drawn by people get between 8.0 and 9.3."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Mean rating from 1 (nonsense) to 10 (no visible error), one center point, 1,000 masks per dataset</text><line class="grid" x1="110.0" y1="40" x2="110.0" y2="310"/><text class="t-tick" x="110.0" y="326.0" text-anchor="middle">4</text><line class="grid" x1="216.7" y1="40" x2="216.7" y2="310"/><text class="t-tick" x="216.7" y="326.0" text-anchor="middle">5</text><line class="grid" x1="323.3" y1="40" x2="323.3" y2="310"/><text class="t-tick" x="323.3" y="326.0" text-anchor="middle">6</text><line class="grid" x1="430.0" y1="40" x2="430.0" y2="310"/><text class="t-tick" x="430.0" y="326.0" text-anchor="middle">7</text><line class="grid" x1="536.7" y1="40" x2="536.7" y2="310"/><text class="t-tick" x="536.7" y="326.0" text-anchor="middle">8</text><line class="grid" x1="643.3" y1="40" x2="643.3" y2="310"/><text class="t-tick" x="643.3" y="326.0" text-anchor="middle">9</text><line class="grid" x1="750.0" y1="40" x2="750.0" y2="310"/><text class="t-tick" x="750.0" y="326.0" text-anchor="middle">10</text><text class="t-tick" x="98.0" y="63.3" text-anchor="end">LVIS v0.5</text><line class="edge-dim" x1="376.7" y1="59.3" x2="590.0" y2="59.3"/><g class="mark"><title>LVIS v0.5, RITM: 6.5</title><circle class="s2 ring" cx="376.7" cy="59.3" r="6"/></g><g class="mark"><title>LVIS v0.5, SAM, single output: 7.7</title><circle class="s1 ring" cx="504.7" cy="59.3" r="6"/></g><g class="mark"><title>LVIS v0.5, SAM: 8.1</title><circle class="s3 ring" cx="547.3" cy="59.3" r="6"/></g><g class="mark"><title>LVIS v0.5, masks drawn by people: 8.5</title><rect class="box-ghost" x="585.0" y="54.3" width="10" height="10" rx="1"/></g><text class="t-tick" x="98.0" y="101.9" text-anchor="end">VISOR</text><line class="edge-dim" x1="355.3" y1="97.9" x2="590.0" y2="97.9"/><g class="mark"><title>VISOR, RITM: 6.3</title><circle class="s2 ring" cx="355.3" cy="97.9" r="6"/></g><g class="mark"><title>VISOR, SAM, single output: 7.5</title><circle class="s1 ring" cx="483.3" cy="97.9" r="6"/></g><g class="mark"><title>VISOR, SAM: 8.3</title><circle class="s3 ring" cx="568.7" cy="97.9" r="6"/></g><g class="mark"><title>VISOR, masks drawn by people: 8.5</title><rect class="box-ghost" x="585.0" y="92.9" width="10" height="10" rx="1"/></g><text class="t-tick" x="98.0" y="140.4" text-anchor="end">DRAM</text><line class="edge-dim" x1="312.7" y1="136.4" x2="536.7" y2="136.4"/><g class="mark"><title>DRAM, RITM: 5.9</title><circle class="s2 ring" cx="312.7" cy="136.4" r="6"/></g><g class="mark"><title>DRAM, SAM, single output: 6.8</title><circle class="s1 ring" cx="408.7" cy="136.4" r="6"/></g><g class="mark"><title>DRAM, SAM: 7.7</title><circle class="s3 ring" cx="504.7" cy="136.4" r="6"/></g><g class="mark"><title>DRAM, masks drawn by people: 8.0</title><rect class="box-ghost" x="531.7" y="131.4" width="10" height="10" rx="1"/></g><text class="t-tick" x="98.0" y="179.0" text-anchor="end">IBD</text><line class="edge-dim" x1="440.7" y1="175.0" x2="579.3" y2="175.0"/><g class="mark"><title>IBD, RITM: 7.1</title><circle class="s2 ring" cx="440.7" cy="175.0" r="6"/></g><g class="mark"><title>IBD, SAM, single output: 7.9</title><circle class="s1 ring" cx="526.0" cy="175.0" r="6"/></g><g class="mark"><title>IBD, SAM: 8.3</title><circle class="s3 ring" cx="568.7" cy="175.0" r="6"/></g><g class="mark"><title>IBD, masks drawn by people: 8.4</title><rect class="box-ghost" x="574.3" y="170.0" width="10" height="10" rx="1"/></g><text class="t-tick" x="98.0" y="217.6" text-anchor="end">NDD20</text><line class="edge-dim" x1="366.0" y1="213.6" x2="632.7" y2="213.6"/><g class="mark"><title>NDD20, RITM: 6.4</title><circle class="s2 ring" cx="366.0" cy="213.6" r="6"/></g><g class="mark"><title>NDD20, SAM, single output: 8.2</title><circle class="s1 ring" cx="558.0" cy="213.6" r="6"/></g><g class="mark"><title>NDD20, SAM: 8.6</title><circle class="s3 ring" cx="600.7" cy="213.6" r="6"/></g><g class="mark"><title>NDD20, masks drawn by people: 8.9</title><rect class="box-ghost" x="627.7" y="208.6" width="10" height="10" rx="1"/></g><text class="t-tick" x="98.0" y="256.1" text-anchor="end">OVIS</text><line class="edge-dim" x1="334.0" y1="252.1" x2="622.0" y2="252.1"/><g class="mark"><title>OVIS, RITM: 6.1</title><circle class="s2 ring" cx="334.0" cy="252.1" r="6"/></g><g class="mark"><title>OVIS, SAM, single output: 7.2</title><circle class="s1 ring" cx="451.3" cy="252.1" r="6"/></g><g class="mark"><title>OVIS, SAM: 7.7</title><circle class="s3 ring" cx="504.7" cy="252.1" r="6"/></g><g class="mark"><title>OVIS, masks drawn by people: 8.8</title><rect class="box-ghost" x="617.0" y="247.1" width="10" height="10" rx="1"/></g><text class="t-tick" x="98.0" y="294.7" text-anchor="end">iShape</text><line class="edge-dim" x1="206.0" y1="290.7" x2="675.3" y2="290.7"/><g class="mark"><title>iShape, RITM: 4.9</title><circle class="s2 ring" cx="206.0" cy="290.7" r="6"/></g><g class="mark"><title>iShape, SAM, single output: 6.2</title><circle class="s1 ring" cx="344.7" cy="290.7" r="6"/></g><g class="mark"><title>iShape, SAM: 7.1</title><circle class="s3 ring" cx="440.7" cy="290.7" r="6"/></g><g class="mark"><title>iShape, masks drawn by people: 9.3</title><rect class="box-ghost" x="670.3" y="285.7" width="10" height="10" rx="1"/></g><rect class="s2" x="110" y="341" width="10" height="10" rx="2"/><text class="t-tick" x="126.0" y="350.0" text-anchor="start">RITM</text><rect class="s1" x="176.0" y="341" width="10" height="10" rx="2"/><text class="t-tick" x="192.0" y="350.0" text-anchor="start">SAM, single output</text><rect class="s3" x="340.0" y="341" width="10" height="10" rx="2"/><text class="t-tick" x="356.0" y="350.0" text-anchor="start">SAM</text><rect class="box-ghost" x="500" y="341" width="10" height="10" rx="1"/><text class="t-tick" x="516.0" y="350.0" text-anchor="start">masks drawn by people</text></svg><figcaption>The mean ratings of the human study (Figure 18 of the paper). On every dataset, SAM is above RITM, by 1.2 to 2.2 points, and above single-output SAM. The masks drawn by people are still higher. For OVIS, we corrected a mix-up in the legend of the paper.</figcaption></figure>

SAM sits between RITM and the masks drawn by people. On five of the seven datasets, it is within 0.4 of the people. 

Look at OVIS in the original figure. Its legend gives 7.2 for SAM and 7.7 for single-output SAM, the wrong way round. Three other places show this: the bars of the same plot, panel (b) of Figure 9, and Table 8. 

In Table 8, SAM is above RITM by 1.38 to 1.84 on OVIS. With 7.7, the gap is $$7.7 - 6.1 = 1.6$$, which fits. With 7.2, it would be only 1.1. So our chart gives 7.7 to SAM.

The error bars in panel (b) are **95% confidence intervals**. If you repeat the study many times and draw such a range each time, about 95% of the ranges hold the true mean. With 1,000 ratings per bar, the intervals are narrow, from ±0.06 to ±0.17 in the legends. So differences of a whole point are not luck.

## Two judges, one mask

Put the two judges side by side for a click on a phone where SAM cuts out only its print.

| | IoU with the reference | A human judge |
|---|---|---|
| What it sees | the mask and one stored answer | the photo, the click and the mask |
| A good mask of another valid object | a very low score | a high mark |
| A mask with loose edges like the reference | a high score | a lower mark |
| Cost for each mask | almost nothing | about 90 seconds |
| Same result from another judge | always | not exactly: five people had a spread of 0.83 |

So neither judge is enough alone. The IoU is cheap, and it never gets tired. The person sees what the user would see. The paper uses the IoU for all 23 datasets and people for 7 of them. Among the 7 are datasets where SAM wins on IoU and datasets where it loses.

How sure is a mean of 1,000 marks? Say the marks of different masks have a standard deviation of 2 points. (This is our round number for the example.) The mean of 1,000 marks then has a standard error of $$2 / \sqrt{1000} = 0.063$$. A 95% interval reaches 1.96 standard errors to each side: $$1.96 \times 0.063 = 0.12$$. That is the size of the intervals in the paper, ±0.06 to ±0.17.

> [!TAKEAWAYS] Key takeaways
> - **An IoU needs an answer sheet,** and the sheet knows only one of several right answers. It also carries the habits of the people who drew it.
> - **People rate SAM higher than RITM on all seven datasets,** by 1.2 to 2.2 points on a scale from 1 to 10.
> - **On paintings and drone pictures the judges disagree:** the IoU prefers RITM, and people prefer SAM.
> - **Three questions make a mark:** is it a valid object, is the edge clean, and does it match the click?
> - **Check a figure against its neighbours.** For OVIS, a legend in the appendix has two models the wrong way round. Three other places show it.

## Check yourself

<details>
<summary>A model copies the loose edges of its training masks. Which judge rewards it?</summary>

The IoU, because the reference masks have the same loose edges. A person sees only a loose edge and gives a lower mark.

</details>

<details>
<summary>Five people rated the same mask with an average spread of 0.83. Why did the team check this first?</summary>

If five people give similar marks, one person for each mask is enough. Then the same budget covers five times more masks.

</details>

<details>
<summary>1,000 masks, 4 sources and 90 seconds each: how long does one dataset take?</summary>

$$4{,}000 \times 90 = 360{,}000$$ seconds, which is 100 hours of work.

</details>

## Try it yourself

Be the second judge. Open the [live demo](/papers/sam/demo), make five masks and give each one a mark from 1 to 10 with the three questions of the paper. Ask a friend to mark the same five without seeing your marks. How far apart are you on average, and on which mask the most? Talk about that one: it shows which of the three questions you read differently.

**Next:** [Edges and proposals](sam-edges-and-proposals.md) gives SAM two jobs that it was never trained for.

