---
title: "Foundation Models: From Words to Masks"
description: "GPT-3 does new jobs from a text prompt, and CLIP does it for pictures. The authors of SAM want the same for masks. But masks are rare on the web, and that changes everything."
part: 1.3
covers: "§1 (language, vision and the three questions)"
date: 2026-10-15
tags: [sam, segmentation, foundation-models, computer-vision]
---

A calculator does a new sum each time you press the keys. Nobody opens it to change the wiring. Large language models work in the same way: you type a new request, and the same model does a new job.

The authors of Segment Anything wanted this for pictures: one trained model, and a click or a box in place of the text. They call such a model a **foundation model**. **What does the recipe need, and why is it so much harder for masks than for words?**

## Foundation models in language {§1}

The introduction of the paper starts with language models.

> [!PAPER] · §1 Introduction · page 1
> [![The first paragraph of the introduction: Large language models pre-trained on web-scale datasets are revolutionizing NLP with strong zero-shot and few-shot generalization. These foundation models can generalize to tasks and data distributions beyond those seen during training. This capability is often implemented with prompt engineering in which hand-crafted text is used to prompt the language model to generate a valid textual response for the task at hand](/img/papers/sam/p1-intro-llm-1.png)](/img/papers/sam/p1-intro-llm-1.png)
>
> **What it says:** large language models, trained on text from the web, show "strong zero-shot and few-shot generalization". The paper calls them "foundation models". You use them with "prompt engineering": you write a text that makes the model give "a valid textual response for the task at hand".
>
> **What it means:**
>
> Models such as GPT-3 first read a very large amount of text from the internet. This is the "pre-training". After that, they do new tasks with no examples (zero-shot) or with a few examples in the prompt (few-shot). The paper calls them "foundation models": one model is the base for many tasks, as the foundation of a building carries many rooms. To use one, a person writes the prompt carefully, by hand. This is "prompt engineering".
>
> Why does a paper about pictures start with language models? Because the authors want to copy their recipe: much data, one large training, and then a prompt for each new task. The rest of the paper uses this recipe for pictures.
>
> Remember the word "valid" in "a valid textual response". A question can have many good answers. The model must give *one* good answer, not *the* one exact answer. §2 uses the same word for masks.

> [!DEFINITION] Large language model (LLM)
> A very large neural network that has training on text from the internet. GPT-3 is an example. Its job in training is to predict the next token: a word or a piece of a word. The abbreviation NLP means **natural language processing**, the field that works with text.

> [!DEFINITION] Few-shot
> Give the model a few examples of the task in the prompt, and no more training. For example: "cat → chat, dog → chien, bird → ?". Zero-shot gives no example. Few-shot gives a small number of examples.

> [!DEFINITION] Prompt engineering
> The work to find a prompt that makes a trained model do the task that you want. For language models, you change the words of the prompt. For SAM, you change the points, boxes or masks that you give it, or you build a program that makes them.

The paragraph continues in the right column:

> [!PAPER] · §1 Introduction · page 1
> [![The end of the first paragraph: When scaled and trained with abundant text corpora from the web, these models' zero and few-shot performance compares surprisingly well to (even matching in some cases) fine-tuned models. Empirical trends show this behavior improving with model scale, dataset size, and total training compute](/img/papers/sam/p1-intro-llm-2.png)](/img/papers/sam/p1-intro-llm-2.png)
>
> **What it says:** zero-shot and few-shot results of large models are near to fine-tuned models, and they become better "with model scale, dataset size, and total training compute".
>
> **What it means:**
>
> On some tasks, a large model that only reads the task comes close to a model with special training for it. On other tasks, the gap stays large. The paper also says that the results become better with three things: a larger model, more data and more computing power. "Empirical" means that people saw this in experiments. It is an observation, not a proof.
>
> Now ask: which of the three can the SAM team increase? A larger model is easy: use a larger network. More computing power is easy for Meta: use more GPUs. More data is the hard one, because no set of masks was large enough. So the one blocked control is the data. This is why half of the paper is about data.

The paper cites GPT-3 here as reference [10]. The GPT-3 abstract states the zero-shot and few-shot idea clearly:

> [!PAPER] Brown et al. (2020), GPT-3 · Abstract · page 1
> [![The GPT-3 abstract: we train GPT-3, an autoregressive language model with 175 billion parameters, and test its performance in the few-shot setting. For all tasks, GPT-3 is applied without any gradient updates or fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction with the model](/img/papers/sam/p1-gpt3-abstract.png)](/img/papers/sam/p1-gpt3-abstract.png)
>
> **What it says:** GPT-3 has "175 billion parameters". It does each task "without any gradient updates or fine-tuning". The task is "specified purely via text interaction with the model".
>
> **What it means:**
>
> GPT-3 has 175 billion learned numbers. SAM ViT-H has 641 million, about 270 times fewer. "Without any gradient updates" means that these numbers do not change. A gradient update is the step of training that changes the numbers, so no update means no training. You give the task only with words.
>
> Think of a calculator that you never program again. You only type different questions. This is GPT-3 with prompts. SAM wants the same property: its weights stay fixed, and only the clicks and the boxes change.

The figure puts the two kinds of prompt side by side.

<figure class="fig"><svg viewBox="0 0 760 262" role="img" aria-label="Left: a language model gets a text prompt and returns text. Right: SAM gets a point, box, mask or text prompt plus a picture, and returns a mask."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="190.0" y="24.0" text-anchor="middle">Language model</text><text class="t-title" x="570.0" y="24.0" text-anchor="middle">SAM</text><line class="edge-dim" x1="380.0" y1="12.0" x2="380.0" y2="260.0"/><rect class="box-1" x="40.0" y="44.0" width="300.0" height="54.0" rx="8"/><text class="t-tick" x="190.0" y="66.0" text-anchor="middle">prompt (text):</text><text class="t-note" x="190.0" y="86.0" text-anchor="middle">"Translate to French: cat"</text><line class="edge" x1="190.0" y1="102.0" x2="190.0" y2="128.0" marker-end="url(#ah)"/><rect class="box-on" x="110.0" y="132.0" width="160.0" height="40.0" rx="8"/><text class="t-note" x="190.0" y="157.0" text-anchor="middle">model</text><line class="edge" x1="190.0" y1="176.0" x2="190.0" y2="202.0" marker-end="url(#ah)"/><rect class="box-3" x="40.0" y="206.0" width="300.0" height="40.0" rx="8"/><text class="t-note" x="190.0" y="231.0" text-anchor="middle">answer (text): "chat"</text><rect class="box-1" x="420.0" y="44.0" width="70.0" height="54.0" rx="8"/><text class="t-tick" x="455.0" y="90.0" text-anchor="middle">point</text><rect class="box-1" x="500.0" y="44.0" width="70.0" height="54.0" rx="8"/><text class="t-tick" x="535.0" y="90.0" text-anchor="middle">box</text><rect class="box-1" x="580.0" y="44.0" width="70.0" height="54.0" rx="8"/><text class="t-tick" x="615.0" y="90.0" text-anchor="middle">mask</text><rect class="box-1" x="660.0" y="44.0" width="70.0" height="54.0" rx="8"/><text class="t-tick" x="695.0" y="90.0" text-anchor="middle">text</text><circle class="s3" cx="455" cy="66" r="6"/><rect class="edge-on" x="516" y="54" width="38" height="24" rx="2" style="fill:none"/><ellipse class="s1" cx="615" cy="66" rx="20" ry="11" style="fill-opacity:0.7"/><text class="t-tick" x="695.0" y="70.0" text-anchor="middle">"cat"</text><line class="edge" x1="570.0" y1="102.0" x2="570.0" y2="128.0" marker-end="url(#ah)"/><rect class="box-on" x="490.0" y="132.0" width="160.0" height="40.0" rx="8"/><text class="t-note" x="570.0" y="157.0" text-anchor="middle">SAM + the picture</text><line class="edge" x1="570.0" y1="176.0" x2="570.0" y2="202.0" marker-end="url(#ah)"/><rect class="box-3" x="400.0" y="206.0" width="340.0" height="40.0" rx="8"/><text class="t-note" x="570.0" y="231.0" text-anchor="middle">answer: a valid mask (and a score)</text></svg><figcaption>Left: a language model gets a text prompt and gives text. Right: SAM gets a point, a box or a mask, together with a picture, and it gives a valid mask and a score. (Text works only in a special version of SAM.)</figcaption></figure>

## Foundation models in vision {§1}

> [!PAPER] · §1 Introduction · page 1
> [![The second paragraph of the introduction: Foundation models have also been explored in computer vision, albeit to a lesser extent. Perhaps the most prominent illustration aligns paired text and images from the web. For example, CLIP and ALIGN use contrastive learning to train text and image encoders that align the two modalities. Once trained, engineered text prompts enable zero-shot generalization to novel visual concepts and data distributions. Such encoders also compose effectively with other modules to enable downstream tasks, such as image generation (e.g., DALL·E). While much progress has been made on vision and language encoders, computer vision includes a wide range of problems beyond this scope, and for many of these, abundant training data does not exist](/img/papers/sam/p1-intro-clip.png)](/img/papers/sam/p1-intro-clip.png)
>
> **What it says:** in vision, the best known foundation models are CLIP and ALIGN. They "use contrastive learning to train text and image encoders". Text prompts then give "zero-shot generalization to novel visual concepts". These encoders also work as parts of larger systems, for example image generation with DALL·E. But for many vision problems, "abundant training data does not exist".
>
> **What it means:**
>
> In vision, the best known foundation models are CLIP and ALIGN. The web has many pictures with text next to them, for example captions. These pairs are free training data, and CLIP learns which caption goes with which picture. After the training, you write "a photo of a dog", and CLIP finds the pictures of dogs with no more training. CLIP can also work as one part of a larger system, as a brick works as one part of a wall. DALL·E uses it in this way.
>
> The most important sentence is the last one: for many vision problems, "abundant training data does not exist". CLIP could use words that people had already written next to their pictures. "Two cats on a sofa" teaches which words fit the photo. But it does not say which pixels belong to which cat, and SAM needs exactly that. So the method of CLIP, "collect the data from the web", does not work for masks.

> [!DEFINITION] Contrastive learning
> A training method that puts matching pairs near each other and non-matching pairs far apart. CLIP gets pictures with their captions. It learns to give a picture and its own caption similar embeddings, and to give a picture and a wrong caption different embeddings.

> [!DEFINITION] Modality
> One kind of data: text, pictures, sound or video. "Align the two modalities" means: make the embeddings of text and of pictures comparable, so that a picture of a dog and the text "a dog" give similar vectors.

The CLIP abstract gives the method in one sentence:

> [!PAPER] Radford et al. (2021), CLIP · Abstract · page 1
> [![Part of the CLIP abstract: the simple pre-training task of predicting which caption goes with which image is an efficient and scalable way to learn state-of-the-art image representations from scratch on a dataset of 400 million (image, text) pairs collected from the internet. After pre-training, natural language is used to reference learned visual concepts, enabling zero-shot transfer of the model to downstream tasks](/img/papers/sam/p1-clip-abstract.png)](/img/papers/sam/p1-clip-abstract.png)
>
> **What it says:** CLIP learns by "predicting which caption goes with which image", on "400 million (image, text) pairs collected from the internet". After training, "natural language is used to reference learned visual concepts", and this gives "zero-shot transfer".
>
> **What it means:**
>
> CLIP learns with a matching game. It gets a large group of pictures and their captions, mixed, and it must find the correct caption for each picture. The game is cheap, and it becomes better with more data. Nobody made the 400 million labels for CLIP: the captions already existed on the web.
>
> Compare this with SAM. A CLIP label cost almost nothing. A SAM label is a mask, and even with SAM's help, a person needed 14 to 34 seconds for one mask ([the data engine](part-4-data-engine-and-sa-1b.md)). At 14 seconds for each mask, 1.1 billion masks take about 4.3 million hours of work. SAM must find a different way.

The paragraph also says that CLIP "composes" with other modules: DALL·E uses CLIP as one part of an image generator. Composition is an important idea in SAM. SAM can also be one part of a larger system: a detector finds the boxes, and SAM makes the masks.

## The goal: a foundation model for segmentation {§1}

> [!PAPER] · §1 Introduction · page 1
> [![The goal paragraph: In this work, our goal is to build a foundation model for image segmentation. That is, we seek to develop a promptable model and pre-train it on a broad dataset using a task that enables powerful generalization. With this model, we aim to solve a range of downstream segmentation problems on new data distributions using prompt engineering. The success of this plan hinges on three components: task, model, and data. To develop them, we address the following questions about image segmentation: 1. What task will enable zero-shot generalization? 2. What is the corresponding model architecture? 3. What data can power this task and model?](/img/papers/sam/p1-intro-goal.png)](/img/papers/sam/p1-intro-goal.png)
>
> **What it says:** "our goal is to build a foundation model for image segmentation". The model is "promptable". It has pre-training "on a broad dataset", and then it solves new segmentation problems "using prompt engineering". The plan has "three components: task, model, and data", and three questions.
>
> **What it means:**
>
> The goal is one model for many segmentation jobs. First, the model has one large training on many types of pictures. Then it solves new jobs, on new types of pictures, with prompts. The difficult part is the training job.
>
> For GPT-3, the job "predict the next word" teaches grammar, facts and some reasoning. Which job teaches a general skill for pictures? This is the open question.
>
> This paragraph is the recipe of the language paragraph, with some words changed. "Language model" becomes "segmentation model", and "text prompt" becomes "segmentation prompt". The three questions are also the plan of the paper. §2 answers question 1, §3 answers question 2, and §4 and §5 answer question 3.

The term "foundation model" comes from a 2021 report from Stanford. The SAM paper cites it as [8] and uses its definition in §8:

> [!PAPER] Bommasani et al. (2021), On the Opportunities and Risks of Foundation Models · §1 · page 3
> [![The definition from the foundation models report: A foundation model is any model that is trained on broad data (generally using self-supervision at scale) that can be adapted (e.g., fine-tuned) to a wide range of downstream tasks](/img/papers/sam/p1-foundation-def.png)](/img/papers/sam/p1-foundation-def.png)
>
> **What it says:** a foundation model is "trained on broad data (generally using self-supervision at scale)" and it "can be adapted (e.g., fine-tuned) to a wide range of downstream tasks".
>
> **What it means:**
>
> A foundation model learns from broad data: many types of data, not one small type. Usually, the data gives its own labels. For text, the next word is the label, and nobody writes it by hand. This is "self-supervision". After the training, you can change the model a little for many later jobs.
>
> SAM fits most of this definition. Its data is broad, and it adapts to many jobs with prompts. One point differs. SAM's image encoder starts with self-supervision: it learned to fill in hidden parts of pictures. But most of SAM's skill comes from masks, and masks are labels. The paper says this itself in [§8](sam-when-to-use-sam.md).

> [!DEFINITION] Foundation model
> One large model, trained once on broad data, that you can use for many different tasks. You adapt it with a prompt or with a small amount of more training. You do not train a new model for each task.

> [!DEFINITION] Downstream task
> A task that you do with a model after its main training. For SAM, downstream tasks include edge detection, object proposals and instance segmentation. "Downstream" means "later in the process".

The three questions are:

1. **What task will enable zero-shot generalization?** The task must teach a skill that is useful for many other tasks. For language, the task is "predict the next word". For SAM, the task is "give a valid mask for any prompt" (§2, [the task](part-2-the-task.md)).
2. **What is the corresponding model architecture?** The model must accept many types of prompt. It must be fast enough for a person to use it, and it must deal with ambiguity (§3, [the model](part-3-the-model.md)).
3. **What data can power this task and model?** The data must be very large and very diverse. No such data existed, so the team made it (§4 and §5, [the data engine](part-4-data-engine-and-sa-1b.md)).

## The papers behind this page

| Short name | Paper | Year | What it is, in one line | Role in the SAM paper |
|---|---|---|---|---|
| GPT-3 [10] | Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) | 2020 | a language model with 175 billion parameters | the zero-shot and few-shot idea |
| Foundation models [8] | Bommasani et al., [*On the Opportunities and Risks of Foundation Models*](https://arxiv.org/abs/2108.07258) | 2021 | the Stanford report that named foundation models | the definition that SAM uses |
| Scaling laws [56] | Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361) | 2020 | loss falls as a power law of model size, data and compute | "model scale, dataset size, and total training compute" |
| CLIP [82] | Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) | 2021 | an image and a text encoder trained on 400 million pairs | a vision foundation model; SAM's text encoder |
| ALIGN [55] | Jia et al., [*Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision*](https://arxiv.org/abs/2102.05918) | 2021 | a CLIP-like model trained on 1.8 billion noisy pairs | a vision foundation model |
| DALL·E [83] | Ramesh et al., [*Zero-Shot Text-to-Image Generation*](https://arxiv.org/abs/2102.12092) | 2021 | an image generator from text | the example of composition |

> [!TAKEAWAYS] Key takeaways
> - **The recipe** is broad data, one large training, and then a prompt for each new job. GPT-3 showed it for text and CLIP for pictures with captions.
> - **A prompt does not change the weights.** It only changes the input.
> - **The blocked control is data.** CLIP found 400 million picture-caption pairs on the web. Masks are rare on the web.
> - **SAM learns mostly from labels.** Only the start of its image encoder is self-supervised. Then it learns from masks, and masks are labels.

## Check yourself

<details>
<summary>What do zero-shot, few-shot and fine-tuning have different?</summary>

Zero-shot gives no example. Few-shot puts a few examples in the prompt. Both leave the weights alone. Fine-tuning trains the model more and changes the weights.

</details>

<details>
<summary>Why could CLIP use 400 million labels, when a mask dataset had fewer than 3 million?</summary>

A caption is already on the web next to its picture, so nobody has to write it again. A mask needs a person who draws an outline, even with help 14 to 34 seconds each.

</details>

## Try it yourself

Compute how long one person would need for 1.1 billion masks at 14 seconds each, with 2,000 hours of work in a year. ($$1.1 \times 10^9 \times 14 / 3600 \approx 4.3$$ million hours, so more than 2,000 years.) What is the largest dataset that a team of 100 people could draw in one year?

**Next:** [Slow once, fast for each click](sam-slow-once-fast-per-click.md) shows the trick that makes the model fast enough.

