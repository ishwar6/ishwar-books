---
title: "Every DeepSeek Model, and What Is Really Open"
description: "A map of DeepSeek's work from 2023 to 2026: each model with its size, context and license, and exactly what you can download, run or rebuild."
date: 2026-11-10
tags: [deepseek, llm, open-weights, licenses]
series: "DeepSeek, From the Ground Up"
series_part: 1
motif: timeline
accent: "#5b8cff"
---

On 20 January 2025, a small lab in Hangzhou put a reasoning model with 671 billion numbers in it on a public website. Anyone could download it. The license was MIT, one of the shortest and most permissive licenses in common use. It allowed commercial use, changes, and even training other models on its answers.

That model was DeepSeek-R1. Its release started a long argument about what "open" means for an AI model. On 1 January 2027, DeepSeek has 107 model repositories on Hugging Face and 47 public code repositories on GitHub. Yet you cannot download the program that trained any of its main models, or the data it was trained on.

This part is the map of the lab's work. It shows the main line of models first, then the one idea you need to read their sizes. Then it takes the word "open" apart, piece by piece. Two more pages hold the reference: every release in order, then the open code and the API prices. Each fact that can change carries the date we checked it.

> [!TIP] The whole idea in one minute
> DeepSeek has one **main line** of general chat models: V2 and V3 (2024), R1, V3.1 and V3.2 (2025), V4 and V4.1 (2026). Around it sit **specialised** models for code, maths proofs, vision and reading documents.
>
> Since V2, the main models are **mixtures of experts**. They are huge in total, but each token uses only a small part: 37B of V3's 671B parameters. DeepSeek publishes the **weights** (under MIT since R1), the code to **run** them, the papers, and many fast **kernels and systems**. It does not publish the code that **trains** its main models or the **data**. So the models are "open weights": you can use, study and change them, but you cannot reproduce them.

{{SK:d1_map|The path of this page. The five stops are the main idea. The two boxes under the line are the two reference pages that follow.}}

## The main line in seven steps

DeepSeek is a company in Hangzhou, founded in 2023. It grew out of a hedge fund that already owned thousands of GPUs. [The page on every release](deepseek-1-every-model-and-what-is-open.md#the-lab-behind-the-models) tells that story.

A lab that releases something almost every month looks confusing from outside. Most of DeepSeek's releases belong to one line of general chat models, and that line has seven steps. Each step kept what worked in the step before and changed one large thing.

Two short forms appear in every size. 671B means 671 billion parameters, and 128K means a context of about 128 thousand tokens. The context is the longest text, prompt and answer together, that the model can handle at once.

{{SK:d1_line|In short: seven steps in three years. V3 is the base of the three steps after it, and V4 raised the context from 128K tokens to one million.}}

| Step | First release | The one large change | Where this series covers it |
|---|---|---|---|
| V2 | May 2024 | Many small experts and a compressed attention memory, in one 236B model | [The V3 architecture page](deepseek-2-the-v3-architecture.md) |
| V3 | December 2024 | The same design at 671B, trained with 8-bit numbers; the base of R1, V3.1 and V3.2 | [The V3 architecture page](deepseek-2-the-v3-architecture.md), [the page on training V3](deepseek-3-training-v3.md) |
| R1 | January 2025 | V3 learns to reason step by step, by reinforcement learning | [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) |
| V3.1 | August 2025 | Chat and reasoning in one model, with a switch | [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) |
| V3.2 | September and December 2025 | Sparse attention: a small scorer picks at most 2,048 tokens for each token to read | [The page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md) |
| V4 | April 2026 | A context of one million tokens, in two sizes called Pro and Flash | [The page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) |
| V4.1 | September 2026 | A model in two halves, with lookup tables for memory and native image input | [The page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) |

Two dense models came before the line: DeepSeek-Coder and DeepSeek LLM 67B, both from November 2023. V2.5 (September 2024) sits between V2 and V3; it merged the chat model and the code model.

Around the main line sit the **side models**, each trained for one job. Coder and Coder-V2 write code. DeepSeekMath and Math-V2 solve maths problems, and Prover proves theorems in a formal language. DeepSeek-VL, Janus and DeepSeek-OCR work with images and documents. Most side models start from a main-line model, and [the page on the specialised models](deepseek-8-the-specialised-models.md) covers each one.

The rest of the series follows the practical questions. [The page on running DeepSeek](deepseek-7-running-deepseek.md) shows what it takes to run these models. [The page on DeepInfer](deepseek-9-deepinfer.md) reads DeepInfer, the serving engine DeepSeek released in 2026. [The maths page](deepseek-10-the-maths-from-zero.md) builds every equation of the series from zero.

## Two sizes for one model

Every model in the table above from V2 on has two sizes, such as "671B total, 37B active". This is the most important idea for reading DeepSeek's numbers.

An older model is **dense**: every block of the network works on every token. A newer DeepSeek model is a **mixture of experts**.

> [!DEFINITION] Mixture of experts (MoE)
> A **mixture of experts** replaces one large block of the network with many small blocks, called **experts**. A small **router** picks a few experts for each token. Only those experts run. Some DeepSeek models also have **shared experts** that every token uses.

Think of a hospital. A dense model is one doctor who must know everything and sees every patient. An MoE model is a hospital with 256 specialists and a receptionist. Each patient sees the receptionist, a family doctor (the shared expert) and 8 specialists. The hospital holds far more knowledge than one doctor, but each patient costs only a few visits.

{{FIG:dense_vs_moe|A dense model sends each token through all of its weights. A DeepSeek-V3 mixture-of-experts layer sends each token to 1 shared expert and 8 of 256 routed experts, so most of the 671B weights are idle for any one token.}}

> [!DEFINITION] Total and active parameters
> **Total parameters** count every weight the model stores. **Active parameters** count only the weights that work on one token. Total size decides how much memory you need. Active size decides roughly how much computation each token costs.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Abstract · page 1
> [![The DeepSeek-V3 abstract, with 671B total parameters with 37B activated for each token, 14.8 trillion, 2.788M H800 GPU hours and The model checkpoints are available at highlighted](/img/deepseek/papers/p1-v3-abstract.png)](/img/deepseek/papers/p1-v3-abstract.png)
>
> **What it says:** "a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token." It was pre-trained "on 14.8 trillion diverse and high-quality tokens" and "requires only 2.788M H800 GPU hours for its full training".
>
> **What it means:**
>
> V3 is the base of almost everything that followed. R1, V3.1, V3.2, the large Prover-V2 and Math-V2 all start from V3's architecture or from a V3 checkpoint. If you learn one DeepSeek model in depth, learn this one. [The V3 architecture page](deepseek-2-the-v3-architecture.md) takes it apart.
>
> The GPU-hour number became famous. At $2 per GPU hour it is about $5.6 million. The paper itself warns what that number leaves out; [the page on every release](deepseek-1-every-model-and-what-is-open.md#2024-experts-latent-attention-and-v3) shows the warning.

### What each size costs you

The two sizes answer two different questions.

The total size answers "will it fit?". Every stored weight needs memory, used or not. V3 ships almost all its weights as 8-bit numbers, one byte each. So 671B weights need about $$671\text{B} \times 1 \text{ byte} = 671 \text{ GB}$$ of memory, far more than one GPU holds.

This is a lower limit. The real download is 688.6 GB, because it also has a small extra module, some 16-bit weights and scale factors. And a running model needs memory for its cache. [The page on running DeepSeek](deepseek-7-running-deepseek.md) does this arithmetic with care.

The active size answers "how much work is one token?". The work grows with the weights that the token passes through. V3 multiplies with about 37B weights for each token, not with 671B. The real speed also depends on the length of the context, the memory and the links between GPUs.

That is the trade a mixture of experts makes: it pays in memory to save computation.

### How 671B becomes 37B

The two sizes follow from a simple count: the part that always runs, plus the experts. For the total you count every expert. For the active size you count only the experts that one token uses.

The always-on part holds attention, the word embeddings, the output layer, the first few dense layers and the routers. The expert part holds many experts in each MoE layer.

$$
N_{\text{total}} = N_{\text{always}} + (E + s)\, P\, L_{\text{moe}}
$$

$$
N_{\text{active}} = N_{\text{always}} + (k + s)\, P\, L_{\text{moe}}
$$

Read them left to right. $$N_{\text{always}}$$ is the number of parameters that every token uses. $$E$$ is the number of routed experts in one MoE layer, and $$k$$ is how many of them the router picks per token. $$s$$ is the number of shared experts. $$P$$ is the size of one expert, and $$L_{\text{moe}}$$ is the number of MoE layers. The two lines differ in one symbol only: $$E$$ in the first, $$k$$ in the second.

These formulas are our own count, not an equation of a paper. One MoE layer stores $$E + s$$ experts of $$P$$ numbers, so it holds $$(E + s)\, P$$. All $$L_{\text{moe}}$$ layers have the same shape, so multiply by $$L_{\text{moe}}$$ and add the part outside the experts. For the active size, repeat the count with the $$k + s$$ experts that run.

Subtract the second line from the first. The always-on part and the shared experts cancel, and what is left is the part that sits idle:

$$
N_{\text{total}} - N_{\text{active}} = (E - k)\, P\, L_{\text{moe}}
$$

A tiny example first. Take a model with 10 always-on parameters, 2 MoE layers, and 4 routed experts of 5 parameters each, with no shared expert. The router picks 1 expert per token. Total: $$10 + 4 \times 5 \times 2 = 50$$. Active: $$10 + 1 \times 5 \times 2 = 20$$. The model stores 50 numbers, each token touches 20, and the idle part is $$(4 - 1) \times 5 \times 2 = 30$$.

Now the real DeepSeek-V3, with values from its `config.json` file. One expert has three weight matrices. Two go from width 7,168 down to 2,048 and one goes back up, so each has $$7168 \times 2048$$ numbers and $$P = 3 \times 7168 \times 2048 = 44{,}040{,}192$$. There are $$E = 256$$ routed experts, $$s = 1$$ shared expert and $$k = 8$$. There are $$L_{\text{moe}} = 58$$ MoE layers, because the first 3 of the 61 layers are dense.

The expert part is $$257 \times 44.04\text{M} \times 58 = 656.5\text{B}$$ in total, but only $$9 \times 44.04\text{M} \times 58 = 23.0\text{B}$$ per token. The always-on part comes from the same file. Attention, for example, has seven tensors in each layer, counted on [the V3 architecture page](deepseek-2-the-v3-architecture.md). They hold 187,107,328 weights, and 61 layers make 11.41 billion.

In billions, the input embedding and the output layer have 0.93 each ($$129{,}280 \times 7{,}168$$). The three dense layers have 1.19 and the routers have 0.11. Together that is $$11.41 + 0.93 + 0.93 + 1.19 + 0.11 = 14.57$$, or 14.56B before rounding each term.

So the total is $$14.6 + 656.5 = 671.1$$, which is 671.0B without the rounding. The active count is $$14.6 + 23.0 = 37.6\text{B}$$. The idle experts are $$248 \times 44.04\text{M} \times 58 = 633.5\text{B}$$, which you must store but do not compute with.

One correction brings the active count closer to the truth. The input embedding is a table with one row for each word piece, and a token reads one row of it, not all 0.93B numbers. Without that table the active count is $$37.55 - 0.93 = 36.6\text{B}$$, and the idle part grows to 634.4B. DeepSeek's own notes on the V3 weights also say 36.6B, and the paper rounds it to 37B.

The assumption under the formula is that every token goes through all $$L_{\text{moe}}$$ MoE layers. That holds for V2 and V3. In V4.1 it breaks. A token still uses the same number of experts in each layer, but most prompt tokens go through only half of the layers. The last row of the next table shows the result. [The V3 architecture page](deepseek-2-the-v3-architecture.md) opens the always-on part, and [the maths page](deepseek-10-the-maths-from-zero.md) builds this count step by step.

### The share of the model that one token uses

One more number makes the two sizes easy to compare: the share of the stored weights that works on one token.

$$
\text{share} = \frac{N_{\text{active}}}{N_{\text{total}}}
$$

Both symbols are the two sizes from above, so the share is a number between 0 and 1. In the tiny model it is $$20 / 50 = 0.4$$, or 40%. For V3 with the published sizes it is $$37 / 671 = 0.055$$, or 5.5%. With our own count it is $$36.6 / 671.0 = 0.055$$, the same 5.5%.

Why not lower? In the experts alone, a token uses 9 of 257, which is 3.5%. The always-on part, apart from the embedding table, is used by every token, and it lifts the share to 5.5%.

| Model | Stored | Works on one token | Share |
|---|---|---|---|
| DeepSeek LLM 67B (dense) | 67B | 67B | 100% |
| V2 | 236B | 21B | 8.9% |
| V3, and also R1, V3.1 and V3.2 | 671B | 37B | 5.5% |
| V4-Flash | 284B | 13B | 4.6% |
| V4-Pro | 1.6T | 49B | 3.1% |
| V4.1-Flash (552B backbone) | 552B | 8B when it reads, 16B when it writes | 1.4%, 2.9% |

The sizes are the published ones, from the abstracts of the papers. For the dense model we write 100%, although it too reads only one row of its embedding table. The shares are our division. The trend is in the last column: the share falls with each generation. The stored size does not always grow, because V4-Flash is a smaller model than V3. The V4.1-Flash shares are shares of the backbone, without its lookup tables.

{{SCENE:ds_p1_floor|Each tile is one billion parameters, and all six floors have the same scale. One token arrives, and only the tiles that work on it rise. In the dense 67B model all 67 tiles rise. In V3, 37 of 671 rise. In V4-Pro, 49 of 1,600 rise. In V4.1-Flash, 8 tiles rise when the model reads and 16 when it writes, and its 196 tiles of lookup tables stand apart.}}

V4.1-Flash needs a word of explanation. Its layers form two halves. When the model reads a long prompt, most prompt tokens go only through the first half, so they use about 8B parameters each. The last tokens of a prompt go through both halves, so a short prompt saves little.

When the model writes its answer, each new token goes through both halves, so it uses about 16B. The reading phase is called prefill and the writing phase is called decode; [Prefill and decode](llm-inference-1-prefill-and-decode.md) explains both.

## What "open" can mean

"DeepSeek is open source" is a common sentence, and it is partly wrong. To see why, follow a model from raw data to an answer on your screen.

{{FIG:release_pipeline|Six steps from training data to answers. DeepSeek publishes the last three for its main models: the weights, the code to run them, and the answers through its API. The first three, the data, the training code and the training run itself, stay in-house; papers describe them.}}

An analogy helps. A compiled program is a file that runs, but you cannot easily read or rebuild it. Its source code is what programmers edit, and anyone with the source can rebuild the program. Model weights are like the compiled program. The training data and training code are like the source.

There is a twist. With ordinary software, a program cannot be changed much without its source. With a model, you can change the weights directly: fine-tune them, prune them or quantize them. You can also train a smaller model on its answers. So weights alone give you far more freedom than a compiled program does. That is why open weights are so useful, even without the full recipe.

> [!DEFINITION] Open weights
> A model has **open weights** when anyone can download its trained parameters and use them under a published license. Open weights let you run, study and fine-tune the model. They do not let you rebuild it from scratch.

> [!DEFINITION] Open source (for AI)
> The Open Source Initiative published its **Open Source AI Definition 1.0** in October 2024. It asks for three things under open terms. The first is the **parameters** (weights), and the second is the **complete code** to train and run the system. The third is **data information** detailed enough "so that a skilled person can build a substantially equivalent system". The raw data itself need not be shared, but its sources, selection and processing must be described in full.

With these definitions, the question "is DeepSeek open?" becomes a few smaller questions. The grid answers them for three models, two years apart.

{{SK:d1_grid|In short: the weights, the code to run them and the paper are always there. The code to train and the data never are. The one row that changed is the license.}}

The grid has the same answers in every column except the last row. So the next section takes that row.

## The license changed in January 2025

A license is the text that says what you may do with the weights. DeepSeek has used two main ones, and the difference between them is larger than it looks.

> [!DEFINITION] Source-available and responsible-AI licenses
> Some licenses let you read and use a model but add rules about how you may use it, such as a list of forbidden uses. These are not open source licenses in the classic sense, because open source licenses forbid such use restrictions. DeepSeek's first license was of this kind.

The **DeepSeek License Agreement, Version 1.0**, is dated 23 October 2023. It covered all models up to and including the first V3. It allows commercial use. But its Attachment A lists forbidden uses, starting with "For military use in any way" and use to harm minors.

Two clauses matter more than they look. First, you must pass the same restrictions on to all of your own users. Second, the license defines "Derivatives of the Model" to include "distillation methods" and models trained on "synthetic data by the Model".

> [!DEFINITION] Distillation
> **Distillation** trains a small model, the student, on answers that a large model, the teacher, wrote. The student learns to copy the teacher's behaviour at a fraction of the size.

So under the DeepSeek License, a small model trained on DeepSeek-V3's answers also carries V3's restrictions.

R1 changed this. Its model card says: "This code repository and the model weights are licensed under the MIT License." It adds that the R1 series supports "commercial use, allow for any modifications and derivative works, including, but not limited to, distillation for training other LLMs."

{{SK:d1_license|In short: both licenses let you sell a product. The old one adds a list of forbidden uses, and a student model keeps that list. MIT has no list, and the R1 model card says that distillation is allowed.}}

The MIT text itself has one condition: a copy of the model must keep the copyright and license notice. It does not mention distillation; that sentence comes from the model card.

That one change made R1 the default teacher for many small reasoning models in 2025. The V3 line followed two months later. DeepSeek's release note for V3-0324 says: "Models are now released under the MIT License, just like DeepSeek-R1!" Every main model since then, V3.1, V3.2, V4 and V4.1, uses MIT, including the V4 Base models. We read the license file of the newest one, V4.1-Flash-1214, on 1 January 2027: it is MIT.

> [!WARNING] Check the license file, not the label
> Hugging Face shows a license tag on every model page, and DeepSeek's tags are sometimes wrong. The original DeepSeek-V3 repository still ships the DeepSeek License as its `LICENSE-MODEL` file; only V3-0324 and later are MIT. Janus is tagged MIT, but its card says it is "subject to DeepSeek Model License". Prover-V2 ships an MIT file, but its card points to the DeepSeek License. The R1 distills on Llama keep Meta's Llama license. Read the license file and the card text before you ship a product.

## What you can download, run and rebuild

Now put the pieces together: what DeepSeek gives you, and what it keeps.

You **can** download the weights of every main DeepSeek model, from LLM 67B to V4.1-Flash-1214, plus most side models. Since R1 (and since V3-0324 for the V3 line), almost all of them are MIT, so commercial use, fine-tuning and distillation are allowed. Read the license file of older models and of the few with mixed labels.

You **can** run them with DeepSeek's reference code, with DeepInfer (V4.1-Flash only), or with open engines such as vLLM, SGLang and llama.cpp. The big ones need many GPUs; [the page on running DeepSeek](deepseek-7-running-deepseek.md) does the memory arithmetic.

You **can** read how they were built in more than 30 papers. You can also reuse the kernels, communication libraries, schedulers and file system that DeepSeek trains and serves with.

You **cannot** download the pre-training data, the data filters, the HAI-LLM training framework, or the reinforcement learning code behind R1. So you cannot reproduce any DeepSeek main model exactly. Anything you train from the papers is a new model, not a copy.

So DeepSeek's main models are **open-weight models with open inference and an open low-level stack**. They are not open source AI by the OSI definition; [the scorecard](deepseek-1-every-model-and-what-is-open.md#open-weights-or-open-source-a-scorecard) checks that definition line by line.

> [!TIP] In production
> For almost every practical use, open weights under MIT are what you need. You can run the model on your own hardware, fine-tune it, quantize it, distill it and sell a product built on it. You cannot audit exactly what went into training, and you cannot retrain it with one part of the data removed. If your use needs those two things, for example a strict legal audit of training data, open weights are not enough.

That is the main idea, complete: one line of models in seven steps, two sizes for each model, and open weights without the recipe. Two reference pages go deeper. [Every release in order](deepseek-1-every-model-and-what-is-open.md#the-lab-behind-the-models) has the lab, each model with the passage that announced it, and the sizes counted from the real files. [Open code, closed data and API prices](deepseek-1-every-model-and-what-is-open.md#what-was-released-model-by-model) takes the released pieces one at a time.

> [!TAKEAWAYS]
> - DeepSeek's main line has seven steps: V2 and V3 (2024), R1, V3.1 and V3.2 (2025), V4 and V4.1 (2026). The newest model on 1 January 2027 is V4.1-Flash-1214.
> - From V2 on, the main models are mixtures of experts: V3 stores 671B parameters but uses 37B per token, 5.5% of the weights.
> - The share that works on one token falls with each generation. V4-Pro uses 49B of 1.6T. V4.1-Flash uses 8B to read a token and 16B to write one.
> - Weights were under the DeepSeek License, whose use restrictions even cover distilled models. R1 moved to MIT in January 2025, and the V3 line followed with V3-0324.
> - DeepSeek publishes weights, inference code, papers and much of its low-level infrastructure.
> - It has never published the pre-training data, the HAI-LLM training framework, or R1's reinforcement learning code. So its models are open weights, not open source AI by the OSI definition.

**Next:** [Every DeepSeek release in order](deepseek-1-every-model-and-what-is-open.md#the-lab-behind-the-models) is the full record behind the seven steps. If you want the architecture first, go to [the V3 architecture](deepseek-2-the-v3-architecture.md).

## References

1. DeepSeek-AI. [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434). 2024.
2. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024.
3. DeepSeek-AI. [*DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*](https://arxiv.org/abs/2606.19348). 2026.
4. DeepSeek-AI. [*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*](https://arxiv.org/abs/2609.19969). 2026.
5. The [notes on the V3 weights](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md), the [DeepSeek License Agreement](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/LICENSE-MODEL), the [R1 model card](https://huggingface.co/deepseek-ai/DeepSeek-R1) and the [V3-0324 release note](https://api-docs.deepseek.com/news/news250325).
6. [deepseek-ai on Hugging Face](https://huggingface.co/deepseek-ai) and [on GitHub](https://github.com/deepseek-ai), counted on 1 January 2027; the [V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
7. Open Source Initiative. [*The Open Source AI Definition 1.0*](https://opensource.org/ai/open-source-ai-definition). 2024.

<!--PAGE
slug: deepseek-every-release-in-order
title: "Every DeepSeek Release in Order, 2023 to 2026"
description: "The lab behind DeepSeek and each release from 2023 to December 2026, with sizes counted from the real config files and a guide to which model to use."
-->

DeepSeek has released a model, an update or a paper almost every month since late 2023. [Part 1](deepseek-1-every-model-and-what-is-open.md) reduced that to seven steps. Here is the longer record: the lab, then each release with the passage of the paper that announced it, then all of them in one table.

The list is checked against the lab's own pages. On 1 January 2027 the Hugging Face page of DeepSeek has 107 model repositories, and the newest is V4.1-Flash-1214.

## The lab behind the models

DeepSeek is a Chinese AI company. Its legal name, from its own license file, is Hangzhou DeepSeek Artificial Intelligence Fundamental Technology Research Co., Ltd. Its Hugging Face page says only that it was "founded in 2023" and is "dedicated to making AGI a reality". Its founder and CEO is Liang Wenfeng, who also appears as an author on its papers.

DeepSeek grew out of High-Flyer, a Chinese quantitative hedge fund that Liang co-founded. A quantitative fund trades with computer models, so it already owned many GPUs before large language models became popular. DeepSeek's own papers confirm the link: the Fire-Flyer paper thanks "our colleagues at DeepSeek-AI and High-Flyer Quant".

The clusters have names. Fire-Flyer 1 was built in 2019; DeepSeek's papers mention "our Fire-Flyer 1 experiments" but give no size for it. Fire-Flyer 2 is described in detail, in a paper presented at the SC24 supercomputing conference.

> [!PAPER] DeepSeek-AI (2024), Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning · Abstract · page 1
> [![The Fire-Flyer abstract, with deployed the Fire-Flyer 2 with 10,000 PCIe A100 GPUs and reducing costs by half highlighted](/img/deepseek/papers/p1-fireflyer.png)](/img/deepseek/papers/p1-fireflyer.png)
>
> **What it says:** "we deployed the Fire-Flyer 2 with 10,000 PCIe A100 GPUs, achieved performance approximating the DGX-A100 while reducing costs by half and energy consumption by 40%."
>
> **What it means:**
>
> NVIDIA sells a premium A100 server, the DGX-A100, with fast links between its GPUs. It also sells a cheaper A100 card that plugs into an ordinary server through a slot called PCIe. DeepSeek bought the cheaper cards, 10,000 of them, and wrote its own software to hide their slower links.
>
> This is a pattern you will see again and again in this series. DeepSeek often works under a hardware limit and wins with software that fits the hardware closely. The same paper describes HFReduce (a faster way for GPUs to add up their results), HaiScale (a training library) and 3FS (a file system). Of these, 3FS was later published as open source.

The V3 paper names a different cluster: 2,048 NVIDIA H800 GPUs. DeepSeek's later hardware paper notes that the H800's links between GPUs run at 400 GB/s, against 900 GB/s on the H100. [The page on training V3](deepseek-3-training-v3.md) covers that training run.

> [!WARNING] Third-party estimates are not DeepSeek's numbers
> Some numbers about DeepSeek that you will read online come from analysts, not from DeepSeek. In January 2025 the research firm SemiAnalysis estimated that DeepSeek and High-Flyer could use about 50,000 Hopper GPUs. It put their server spending at about US$1.6 billion. DeepSeek has not confirmed this. Press reports about funding rounds, headcount and new data centres are also unconfirmed. In this series, a number is DeepSeek's only when it comes from DeepSeek's own papers, model cards, repositories or API documents.

## Every model, in order

The timeline shows the main line with its dates and sizes.

{{FIG:timeline|The main DeepSeek language models from November 2023 to December 2026, with total and active parameters. The band underneath shows the weight license of the flagship models: the DeepSeek License until R1, then MIT.}}

### How to read a model name

DeepSeek's names look like part numbers, and they follow a pattern.

{{SK:d1_name|In short: a name has up to four pieces. The last piece is a date, here 14 December.}}

> [!DEFINITION] Version suffixes like -0324
> DeepSeek names many updates by date. **V3-0324** is a V3 update from 24 March 2025; **R1-0528** is an R1 update from 28 May 2025. A suffix like **-Base** means the model before chat training, and **-Exp** means experimental. **-Lite** and **-Flash** mean smaller, cheaper versions, and **-Pro** means the large one.

So `DeepSeek-V4.1-Flash-1214` is the lab, generation V4.1, the small size, and the update of 14 December. It is the newest main model on 1 January 2027.

### 2023: a dense start

DeepSeek's first public models were **DeepSeek-Coder** and **DeepSeek LLM**. Coder, a set of code models from 1.3B to 33B, appeared in late October and early November 2023. LLM 7B and 67B followed on 29 November 2023. Both were dense models with the same layout as Meta's LLaMA. The 67B model was trained on 2 trillion tokens of English and Chinese text.

The DeepSeek LLM paper states its open stance in one sentence.

> [!PAPER] DeepSeek-AI (2024), DeepSeek LLM: Scaling Open-Source Language Models with Longtermism · §1 · page 3
> [![The introduction of the DeepSeek LLM paper, with release as much information as possible for community reference and 2 trillion tokens highlighted](/img/deepseek/papers/p1-llm-release.png)](/img/deepseek/papers/p1-llm-release.png)
>
> **What it says:** "we build from scratch open-source large language models, and release as much information as possible for community reference. We collect 2 trillion tokens for pre-training".
>
> **What it means:**
>
> "From scratch" is the key word. In 2023 many open models were fine-tuned copies of LLaMA. DeepSeek trained its own model from random numbers, on its own data, with its own tokenizer.
>
> "As much information as possible" is a promise about information, not about every artifact. The paper gives scaling laws, learning rates and batch sizes in detail. It describes the data mostly in words. It does not ship the data or the training program. That split, generous with knowledge and closed on the full recipe, holds for every model in this part.

### 2024: experts, latent attention and V3

In January 2024 came **DeepSeekMoE 16B**, the first DeepSeek mixture of experts. It has 16.4B parameters. By our count from its config file, it uses about 2.8B per token. Its paper introduced two ideas that every later main model kept. One is many small experts in place of a few big ones; the other is shared experts for every token. [The V3 architecture page](deepseek-2-the-v3-architecture.md) explains both.

In February came **DeepSeekMath 7B**. It is small, but its paper introduced GRPO, the reinforcement learning method behind R1 a year later. In March came **DeepSeek-VL**, the first vision-language model.

In May 2024, **DeepSeek-V2** joined the two new ideas into one large model.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model · Abstract · page 1
> [![The DeepSeek-V2 abstract, with 236B total parameters, of which 21B are activated for each token, context length of 128K tokens and The model checkpoints are available at highlighted](/img/deepseek/papers/p1-v2-abstract.png)](/img/deepseek/papers/p1-v2-abstract.png)
>
> **What it says:** "It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens." The last line: "The model checkpoints are available at https://github.com/deepseek-ai/DeepSeek-V2."
>
> **What it means:**
>
> Compare V2 with the 67B dense model from six months earlier. V2 stores 3.5 times as many parameters but uses less than a third as many per token. Its context is 32 times longer: 128K tokens against 4K.
>
> The middle of the abstract names the second invention, Multi-head Latent Attention (MLA). It shrinks the KV cache, the memory that a model keeps for every token it has read. The abstract says the cache is 93.3% smaller than in the 67B model. That number also includes storing the cache in about 6 bits per number. With 16-bit numbers, the 67B model keeps $$2 \times 95 \times 8 \times 128 \times 2 = 389{,}120$$ bytes per token. V2 keeps $$60 \times (512 + 64) \times 2 = 69{,}120$$, which is 82.2% less. At 6 bits V2 keeps 25,920 bytes, which is 93.3% less. [The page on running DeepSeek](deepseek-7-running-deepseek.md#one-token-in-v3) derives both formulas. A small KV cache is what makes long context and cheap serving possible. MLA has its own page on this site: [MQA, GQA and MLA](attention-2-mqa-gqa-mla.md).
>
> The last line matters for this part. "Checkpoints are available" means the weights are downloadable. It says nothing about training code or data, and neither was released.

V2 was too big for most researchers to run. So DeepSeek also released a small sibling with the same design.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V2 · §1 · page 5
> [![The paragraph that introduces DeepSeek-V2-Lite, with we also release DeepSeek-V2-Lite and for the open-source community highlighted](/img/deepseek/papers/p1-v2-lite.png)](/img/deepseek/papers/p1-v2-lite.png)
>
> **What it says:** "we also release DeepSeek-V2-Lite, a smaller model equipped with MLA and DeepSeekMoE, for the open-source community. It has a total of 15.7B parameters, where 2.4B are activated for each token."
>
> **What it means:**
>
> V2-Lite is the model to start with if you want to study DeepSeek's architecture on your own machine. With 16-bit numbers its weights take about 31 GB, which fits on one large GPU. It keeps the compressed cache of MLA and the same kind of experts as the big model. Two details are simpler: it does not compress the queries, and its router is a plain top-k choice.

The rest of 2024 filled in the line. **Prover-V1** (May) and **Prover-V1.5** (August) proved maths theorems in the Lean language. **DeepSeek-Coder-V2** (June) continued training a V2 checkpoint on code. **DeepSeek-V2.5** (September) merged the chat and code models into one. **Janus** (October) and **JanusFlow** (November) generated and understood images in one model. **DeepSeek-VL2** (December) was a vision model built on experts. On 20 November a web-only preview called R1-Lite-Preview showed DeepSeek's first long-reasoning model; its weights were never released.

Then, on 26 December 2024, came **DeepSeek-V3**. Its abstract is quoted in [Part 1](deepseek-1-every-model-and-what-is-open.md#two-sizes-for-one-model): 671B total parameters, 37B active. It was pre-trained "on 14.8 trillion diverse and high-quality tokens" and "requires only 2.788M H800 GPU hours for its full training".

The GPU-hour number became famous. The cost is the hours times the price of one hour: $$2.788\text{M} \times \$2 = \$5.576\text{M}$$. The $2 per GPU hour is the rental price that the paper assumes. The paper itself warns what that number leaves out.

{{SK:d1_zoom|In short: the famous $5.576M is one piece of the whole cost, the final training run. The paper itself says that earlier research and trial runs are not in it.}}

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §1 · page 5
> [![The cost paragraph, with excluding the costs associated with prior research and ablation experiments highlighted](/img/deepseek/papers/p1-v3-cost.png)](/img/deepseek/papers/p1-v3-cost.png)
>
> **What it says:** "Note that the aforementioned costs include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data."
>
> **What it means:**
>
> $5.576M is the rental price of the final training run only. The paper excludes the earlier research and the trial runs. A rental price also does not show what DeepSeek paid to buy GPUs, pay its people or prepare its data; that second list is ours. It is like quoting the fuel for a rocket's last flight as the cost of the space programme. The number is honest, because the paper says exactly what it covers; many headlines dropped that sentence. [The page on training V3](deepseek-3-training-v3.md) breaks down the 2.788M GPU hours.

### 2025: reasoning, the MIT switch and sparse attention

On 20 January 2025 DeepSeek released **R1** and **R1-Zero**. Both have V3's architecture: 671B total, 37B active. R1-Zero learned to reason with reinforcement learning alone; R1 added a small supervised start, and later a second supervised stage and more reinforcement learning. [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) explains how.

The reasoning training was cheap next to the base model. The later Nature version of the R1 paper gives its cost: 147K H800 GPU hours. That is 101K for R1-Zero, 5K for making the supervised data and 41K for R1. At the same $2 per GPU hour, that is $$147\text{K} \times \$2 = \$294\text{K}$$. That is on top of V3's base training, not a replacement for it.

R1 came with six small distilled models: smaller open models fine-tuned on answers from the R1 training pipeline.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning · §1 · page 2
> [![The end of the introduction, with we have distilled several smaller models, made them publicly available and We release DeepSeek-R1 series models to the public highlighted](/img/deepseek/papers/p1-r1-release.png)](/img/deepseek/papers/p1-r1-release.png)
>
> **What it says:** "To enable broader access to powerful AI at a lower energy cost, we have distilled several smaller models and made them publicly available." Then: "We release DeepSeek-R1 series models to the public at https://huggingface.co/deepseek-ai."
>
> **What it means:**
>
> The "smaller models" are not DeepSeek architectures. They are other companies' dense models, Qwen2.5 (1.5B, 7B, 14B, 32B) and Llama 3.1 and 3.3 (8B, 70B), fine-tuned on 800K samples. About 600K are reasoning answers, written by an earlier checkpoint of R1. The rest are general answers, partly from V3's training data. Each one keeps its base model's license, so the Llama students also follow Meta's Llama license, not only MIT.
>
> This matters for "which model should I look at". If you want R1-style reasoning on a laptop or one GPU, a distilled model is the practical choice. If you want to study DeepSeek's own architecture, a distill teaches you nothing about it.

The rest of 2025 moved fast. **Janus-Pro** (27 January) was a better version of Janus. **V3-0324** (March) improved V3 and moved the V3 line to the MIT license. **Prover-V2** (April) was the large version of the theorem provers. **R1-0528** (May) improved R1, with a distilled Qwen3-8B student. **V3.1** (August) joined chat and reasoning into one model with a "thinking" switch. **V3.1-Terminus** (September) was a polish of it.

On 29 September, **V3.2-Exp** added DeepSeek Sparse Attention: a small scorer, the **lightning indexer**, scores all the text so far, and each token then reads at most 2,048 tokens of it. The final **V3.2** and **V3.2-Speciale** followed on 1 December. Between them came **DeepSeek-OCR** (October), which reads documents from images, and **DeepSeekMath-V2** (November), which checks its own proofs. [The page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md) covers the sparse attention.

### 2026: V4, V4.1 and a million tokens

January 2026 brought two research releases: **Engram**, a memory module that looks up short word sequences in a large table, and **DeepSeek-OCR 2**. Then on 24 April, DeepSeek released a preview of **V4**.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence · Abstract · page 1
> [![The DeepSeek-V4 abstract, with 1.6T parameters (49B activated), 284B parameters (13B activated), one million tokens, more than 32T and The model checkpoints highlighted](/img/deepseek/papers/p1-v4-abstract.png)](/img/deepseek/papers/p1-v4-abstract.png)
>
> **What it says:** two models, "DeepSeek-V4-Pro with 1.6T parameters (49B activated) and DeepSeek-V4-Flash with 284B parameters (13B activated)", both "supporting a context length of one million tokens", pre-trained "on more than 32T" tokens.
>
> **What it means:**
>
> V4 split the main line in two. Pro is the largest DeepSeek model so far, at 1.6 trillion parameters. Flash is smaller than V3 in total (284B against 671B) and uses about a third of V3's active parameters per token.
>
> The other headline is the context. V3 read 128K tokens; V4 reads one million, the length of several long novels. The abstract says that at that length, V4-Pro needs "only 27% of single-token inference FLOPs and 10% of KV cache" of V3.2. That saving came from a new attention design, which [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) explains.
>
> Note the date. The arXiv number of this paper starts with 2606, but arXiv lists it as submitted on 26 April 2026. Quote the date, not the number.

The April models were a preview. **V4-Flash-0731** and **V4-Pro-0813** replaced them as the official versions in July and August. Both carry a new speculative decoding module called DSpark, which guesses several tokens at once and checks them in one step. **V4-Flash-Vision-Exp** (August) was the first V4 model that sees images.

On 10 September 2026 came **V4.1-Flash**.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression · Abstract · page 1
> [![The V4.1-Flash abstract, with 552B backbone parameters, one million tokens, activates 16B parameters per token during decode but only 8B parameters during prefill and 45T tokens highlighted](/img/deepseek/papers/p1-v41-abstract.png)](/img/deepseek/papers/p1-v41-abstract.png)
>
> **What it says:** "a multimodal Mixture-of-Experts (MoE) model with 552B backbone parameters and support for contexts of up to one million tokens." The model "activates 16B parameters per token during decode but only 8B parameters during prefill".
>
> **What it means:**
>
> V4.1-Flash breaks the simple rule "one total, one active". Its layers form two halves, an encoder and a decoder. When the model reads your prompt (prefill), most prompt tokens go only through the first half, so they use about 8B parameters each. When it writes its answer (decode), each new token goes through both halves, so it uses about 16B.
>
> The total is also two numbers. The paper counts 552B "backbone" parameters plus 196B in two Engram memory tables. Do not add them into one figure without saying so; the tables are looked up, not multiplied like normal weights.
>
> It is also multimodal: it reads images natively. It was pre-trained on 45T tokens of text and images.

Two updates of V4.1-Flash followed. **V4.1-Flash-1017** came on 17 October 2026. **V4.1-Flash-1214** came on 14 December 2026, and it is the newest main model on 1 January 2027. Its `config.json` file is the same, byte for byte, as the file of the September model. So the shape did not change; the training did.

DeepSeek's change log says the model "was jointly trained on NVIDIA and Ascend 950DT GPUs". Its card says it uses parallel tool calls to shorten long tasks.

Two things have not appeared as of 1 January 2027. DeepSeek's news page of September 2026 refers to a coming "V4.1-Pro", but we found no public weights. Press reports about a vision model called "Thinking with Visual Primitives" cite a GitHub repository that returns "not found"; this series treats it as unconfirmed.

### September to December 2026, release by release

The last four months of 2026 were the busiest of all. The table lists every public release we found in DeepSeek's own sources for those months, one line each. [The page on the late-2026 models](deepseek-late-2026-releases.md) teaches the main ideas in the models among them.

| Date | Release | What it is | Source |
|---|---|---|---|
| 8 and 9 Sep | DeepJIT, DeepSelect | A runtime that compiles kernels for NVIDIA and Ascend chips; top-k kernels for sparse attention | [DeepJIT](https://github.com/deepseek-ai/DeepJIT), [DeepSelect](https://github.com/deepseek-ai/DeepSelect) |
| 10 Sep | V4.1-Flash, `deepseek-recipe` | The new main model, with a prompt encoder library; the API name `deepseek-flash` and lower prices | [release note](https://api-docs.deepseek.com/news/news260910), [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) |
| 17 Sep | The V4.1-Flash paper | The technical report of the model | [arXiv 2609.19969](https://arxiv.org/abs/2609.19969) |
| 19 Sep | The DSec paper | DeepSeek Elastic Compute, the sandbox system that agents train in | [arXiv 2609.22978](https://arxiv.org/abs/2609.22978) |
| 29 and 30 Sep | DeepGEMM-Ascend, DeepEP-Ascend | Ports of two core libraries to Huawei Ascend chips | [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend), [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend) |
| 30 Sep | Two `dsh-` repositories | Internal components of DeepSeek Harness, the lab's agent tool | [GitHub](https://github.com/deepseek-ai) |
| 16 Oct | DeepInfer | The production inference engine, for V4.1-Flash and offline inference | [DeepInfer](https://github.com/deepseek-ai/DeepInfer) |
| 17 Oct | V4.1-Flash-1017; Search and Fetch APIs | A model update; DeepSeek's own search engine opened to developers | [change log](https://api-docs.deepseek.com/updates) |
| 31 Oct | `dsh-superagent-prototype` | A research prototype of a more autonomous coding agent | [GitHub](https://github.com/deepseek-ai/dsh-superagent-prototype) |
| 12 and 13 Nov | `chat-demo`; the application APIs | A demo chat client; web search, file input, URL reading, OCR and speech in the API | [chat-demo](https://github.com/deepseek-ai/chat-demo), [change log](https://api-docs.deepseek.com/updates) |
| 28 Nov | DeepInfer update | Faster decode on NVIDIA chips and tuning for Ascend 950DT | [DeepInfer README](https://github.com/deepseek-ai/DeepInfer) |
| 14 Dec | V4.1-Flash-1214 | A model update: parallel tool calls and control of a computer | [release note](https://api-docs.deepseek.com/news/news261214) |
| 25 Dec | Image search | The Search API finds images by text or by image | [change log](https://api-docs.deepseek.com/updates) |

The dates of the code repositories are the days GitHub says they were created. The other dates are DeepSeek's own, from its change log, its news pages and arXiv. We read all of them on 1 January 2027.

## The catalog in one table

Here is the main line, plus the most useful small models, in one table. Sizes come from the papers and model cards; contexts are the lengths the cards state. The license is the license of the weights. We checked the list against the Hugging Face page of the lab on 1 January 2027.

| Date | Model | Total / active | Context | Weight license |
|---|---|---|---|---|
| Nov 2023 | DeepSeek-Coder 1.3B to 33B | dense | 16K | DeepSeek License |
| Nov 2023 | DeepSeek LLM 7B, 67B | dense | 4K | DeepSeek License |
| Jan 2024 | DeepSeekMoE 16B | 16.4B / 2.8B (our count) | 4K | DeepSeek License |
| Feb 2024 | DeepSeekMath 7B | dense | 4K | DeepSeek License |
| May 2024 | DeepSeek-V2 | 236B / 21B | 128K | DeepSeek License |
| May 2024 | DeepSeek-V2-Lite | 15.7B / 2.4B | 32K | DeepSeek License |
| Jun 2024 | DeepSeek-Coder-V2 (and Lite) | 236B / 21B (16B / 2.4B) | 128K | DeepSeek License |
| Sep 2024 | DeepSeek-V2.5 (and -1210) | 236B / 21B | 128K | DeepSeek License |
| Dec 2024 | DeepSeek-V3 | 671B / 37B | 128K | DeepSeek License |
| Jan 2025 | DeepSeek-R1, R1-Zero | 671B / 37B | 128K | MIT |
| Jan 2025 | R1-Distill (Qwen 1.5B to 32B, Llama 8B, 70B) | dense | 128K (config; trained at up to 32K) | MIT plus the base model's license |
| Mar 2025 | DeepSeek-V3-0324 | 671B / 37B | 128K | MIT |
| Apr 2025 | DeepSeek-Prover-V2 7B, 671B | dense; 671B / 37B | 32K; 128K | unclear (MIT file, card cites DeepSeek License) |
| May 2025 | DeepSeek-R1-0528 | 671B / 37B | 128K | MIT |
| May 2025 | DeepSeek-R1-0528-Qwen3-8B | 8B, dense | 128K (config) | MIT (built on Qwen3-8B-Base, Apache-2.0) |
| Aug 2025 | DeepSeek-V3.1 (Sep: Terminus) | 671B / 37B | 128K | MIT |
| Sep 2025 | DeepSeek-V3.2-Exp | 671B / 37B | 128K | MIT |
| Nov 2025 | DeepSeekMath-V2 | 671B class | 160K (config) | Apache-2.0 |
| Dec 2025 | DeepSeek-V3.2, V3.2-Speciale | 671B / 37B | 128K | MIT |
| Apr 2026 | DeepSeek-V4-Flash, V4-Pro (preview, with Base models) | 284B / 13B; 1.6T / 49B | 1M | MIT |
| Jul, Aug 2026 | DeepSeek-V4-Flash-0731, V4-Pro-0813 | 284B / 13B; 1.6T / 49B | 1M | MIT |
| Sep 2026 | DeepSeek-V4.1-Flash (Oct: -1017, Dec: -1214) | 552B + 196B Engram / 8B prefill, 16B decode | 1M | MIT |

The last row has two totals. The V4.1 paper counts 552B "backbone" parameters plus 196B in Engram memory tables. Do not add them into one figure without saying so; the tables are looked up, not multiplied like normal weights.

### The same table, read from the real config files

Every model on Hugging Face ships a small text file, `config.json`, that describes its shape: the number of layers, the width, the number of experts. These files are a few kilobytes each, so anyone can download them without the weights. Our script `part1_configs.py` downloads 14 of them and counts the parameters from the config fields alone, with no published number as input.

The core of the count for the V2 and V3 families is a direct copy of [the two formulas of Part 1](deepseek-1-every-model-and-what-is-open.md#how-671b-becomes-37b):

```python
def count(c):
    d, L, V = c['hidden_size'], c['num_hidden_layers'], c['vocab_size']
    emb = V * d * (1 if c.get('tie_word_embeddings') else 2)      # input embedding + output head
    attn, norms = attention(c), 2 * d                              # MLA or standard attention, per layer
    ...
    expert = 3 * d * c['moe_intermediate_size']                    # one SwiGLU expert: 3 matrices
    E, S, k = c['n_routed_experts'], c['n_shared_experts'], c['num_experts_per_tok']
    common = emb + L * (attn + norms) + k_dense * dense_ffn + n_moe * router + d
    total = common + n_moe * (E + S) * expert
    active = common + n_moe * (k + S) * expert
    return total, active
```

And this is its real output, from configs fetched on 10 November 2026 (CPU only, a few seconds):

```text
model                      date     layers     d      experts ctx(config)  total(count) active(count)   published
-----------------------------------------------------------------------------------------------------------------
deepseek-coder-33b-base    2023-11      62  7168        dense         16K         33.3B         33.3B   33B / dense, 16K
deepseek-llm-67b-base      2023-11      95  8192        dense          4K         67.4B         67.4B   67B / dense, 4K
deepseek-moe-16b-base      2024-01      28  2048   64+2 top-6          4K         16.4B          2.8B   16.4B / 2.8B, 4K
DeepSeek-V2                2024-05      60  5120  160+2 top-6        160K        235.7B         21.4B   236B / 21B, 128K
DeepSeek-V2-Lite           2024-05      27  2048   64+2 top-6        160K         15.7B          2.7B   15.7B / 2.4B, 32K
DeepSeek-Coder-V2-Instruct 2024-06      60  5120  160+2 top-6        160K        235.7B         21.4B   236B / 21B, 128K
DeepSeek-V2.5              2024-09      60  5120  160+2 top-6        160K        235.7B         21.4B   236B / 21B, 128K
DeepSeek-V3                2024-12      61  7168  256+1 top-8        160K        671.0B         37.6B   671B / 37B, 128K
DeepSeek-R1                2025-01      61  7168  256+1 top-8        160K        671.0B         37.6B   671B / 37B, 128K
DeepSeek-V3.1              2025-08      61  7168  256+1 top-8        160K        671.0B         37.6B   671B / 37B, 128K
DeepSeek-V3.2              2025-12      61  7168  256+1 top-8        160K        671.0B         37.6B   671B / 37B, 128K
DeepSeek-V4-Flash          2026-04      43  4096  256+1 top-6          1M      >278.1B*        >7.6B*   284B / 13B, 1M
DeepSeek-V4-Pro            2026-04      61  7168  384+1 top-6          1M       >1.55T*       >28.2B*   1.6T / 49B, 1M
DeepSeek-V4.1-Flash        2026-09      40  5120  384+1 top-6          1M      >545.0B*        >9.9B*   552B + 196B Engram / 8B / 16B, 1M

* V4 and V4.1 rows count the expert weights only (a lower bound); attention, embeddings and the rest are not counted.
  V4.1-Flash: the 9.9B is all 40 layers; DeepSeek says prefill uses 8B because most prompt tokens skip the decoder half.
ctx(config) is max_position_embeddings; the model cards state the context the model was trained and tested for.

DeepSeek-V3 share of weights one token uses: 5.6%  (37.6B of 671.0B)
DeepSeek-V4-Flash experts alone: 278.1B, which is 98% of the published 284B
Config files read: 14, total size 21.4 KiB
```

Read the output column by column. For every dense, V2 and V3 model, the counted total rounds to the published total. V3.2 is the exception, explained below. So the published sizes are not marketing round numbers; they follow from the shapes in the files.

The active column counts the whole input embedding, so V3 shows 37.6B and not the 36.6B of Part 1. It also has one small mismatch: V2-Lite counts 2.7B, while the paper says 2.4B. Without the input embedding, a table of 0.21B in V2-Lite, the count is 2.45B, close to the paper's number. The paper does not say which parts it counts, so this is our reading.

Three more lessons hide in the output. First, R1 and V3.1 have the same shape as V3; they differ in training, not in size. V3.2 has the same layers and experts, plus a small attention scorer of about 0.85B that this count leaves out. With it, V3.2 has 671.9B weights.

Second, the `max_position_embeddings` field is not the context length: V2-Lite's config says 160K, but its paper says 32K. Trust the card. Third, in V4-Flash the experts alone are 98% of all weights, so almost all of a modern DeepSeek model is experts.

{{FIG:sizes|Total and active parameters of eight DeepSeek models, on a log scale. The large models from V2 on use 3% to 9% of the stored weights for each token. The dense 67B model uses all of its weights for every token.}}

## The families: main line and specialists

The catalog has two kinds of models. The **main line** is the general chat model that DeepSeek serves through its API. The **specialists** are the side models, and most of them start from a main-line model.

{{FIG:families|DeepSeek models in six lanes. The main line runs along the top; reasoning, code, maths, vision and research models sit below it. Arrows show where one model was built on another, for example the 671B Prover-V2 on V3 and Math-V2 on V3.2-Exp.}}

Over time the specialists flow back into the main line. Coder-V2 merged into V2.5, and R1's reasoning merged into V3.1, which has one switch for "thinking" and "non-thinking". Engram, first a research paper, became part of V4.1. Vision moved from separate VL and Janus models into V4.1-Flash itself. So at the end of 2026 the main line does most jobs, and the specialists remain for narrow tasks such as formal proofs and OCR.

Which model should you look at? It depends on what you want to do.

| You want to... | Look at | Why |
|---|---|---|
| Learn DeepSeek's architecture | V3 (paper and reference code), then V2-Lite to run it | V3 is the base of most later models; V2-Lite has the same ideas at 16B |
| Run the newest model yourself | V4.1-Flash-1214 or V4-Pro-0813 | Both MIT; V4.1-Flash uses 8B to 16B per token, V4-Pro is the largest |
| Get R1-style reasoning on one GPU | R1-Distill-Qwen 7B to 32B, or R1-0528-Qwen3-8B | Dense, small, fine-tuned on R1's answers |
| Study reinforcement learning for reasoning | R1 and R1-Zero, with the R1 paper | The reference case; [the page on R1](deepseek-4-r1-and-reasoning-by-rl.md) |
| Study long context and sparse attention | V3.2, then V4 | [The page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md) and [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) |
| Prove theorems in Lean | Prover-V2 (7B or 671B) | Trained for formal proofs |
| Read documents from images | DeepSeek-OCR 2 | Small (about 3B), Apache-2.0 |
| Generate and understand images | Janus-Pro 7B | One model for both directions |
| Call a model over the internet | `deepseek-flash` in the API | V4.1-Flash-1214, the cheapest current option |

> [!TAKEAWAYS]
> - Every main DeepSeek model from V2 on is a mixture of experts; R1 and V3.1 have the same shape as V3 and differ only in training. V3.2 adds a small attention scorer.
> - Counting parameters from the real `config.json` files reproduces the published total of every dense, V2 and V3 model, at the precision DeepSeek gives. V3.2 has 0.85B more for its scorer.
> - V4-Pro (1.6T / 49B) is the largest DeepSeek model; V4.1-Flash has a 552B backbone plus 196B of Engram tables.
> - V3's famous cost, $5.576M, is 2.788M GPU hours at $2 each. It covers the final training run only.
> - The newest main model on 1 January 2027 is V4.1-Flash-1214, with the same `config.json` as the September model. No V4.1-Pro weights are public.
> - The side models flow back into the main line: code into V2.5, reasoning into V3.1, memory tables and vision into V4.1.

**Next:** [Open code, closed data and API prices](deepseek-1-every-model-and-what-is-open.md#what-was-released-model-by-model) takes each released piece in turn: weights, inference code, training code, data, papers, infrastructure and the API.

## References

1. DeepSeek-AI. [*DeepSeek LLM: Scaling Open-Source Language Models with Longtermism*](https://arxiv.org/abs/2401.02954). 2024.
2. DeepSeek-AI. [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434). 2024.
3. DeepSeek-AI. [*Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning*](https://arxiv.org/abs/2408.14158). SC24, 2024.
4. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024.
5. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. Nature version: [*DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*](https://www.nature.com/articles/s41586-025-09422-z), Nature 645, 2025.
6. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
7. DeepSeek-AI. [*DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*](https://arxiv.org/abs/2606.19348). 2026.
8. DeepSeek-AI. [*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*](https://arxiv.org/abs/2609.19969). 2026.
9. Model weights, cards and config files: [deepseek-ai on Hugging Face](https://huggingface.co/deepseek-ai); code: [deepseek-ai on GitHub](https://github.com/deepseek-ai). Both read on 1 January 2027.
10. DeepSeek API [change log](https://api-docs.deepseek.com/updates), read on 1 January 2027.
11. SemiAnalysis. [*DeepSeek Debates*](https://semianalysis.com/2025/01/31/deepseek-debates/). 2025 (third-party estimate, cited only as such).

<!--PAGE
slug: deepseek-open-code-data-and-api
title: "DeepSeek's Open Code, Closed Data and API Prices"
description: "What DeepSeek released for each model: weights, licenses, inference code, kernels and papers. What it kept in-house. And the API names and prices over time."
-->

DeepSeek calls its models open source. [Part 1](deepseek-1-every-model-and-what-is-open.md#what-open-can-mean) gave the short answer: the weights are open, and the recipe is not. Here is the long answer, one released piece at a time. After that comes the API, where the same models are sold by the token.

The facts that can change were read on 1 January 2027: the license files, the DeepInfer README, the change log and the live price page. The page before this one, [every release in order](deepseek-1-every-model-and-what-is-open.md#the-lab-behind-the-models), has the models themselves.

## What was released, model by model

The grid in Part 1 had three columns. The matrix has nine rows, one for each main release, and the sections after it take the columns one at a time.

{{FIG:matrix|What DeepSeek released for nine main-line models. Papers and weights are always there; inference code is there from V2 on; training code and training data are never released, except narrow pieces for Coder and V4. The license changed from the DeepSeek License to MIT with R1.}}

### Weights and the three licenses

Every DeepSeek main model has downloadable weights on Hugging Face, usually as both a Base model and a chat model. V3 and later models ship their main weights in FP8, an 8-bit number format, while the V4 chat models store their routed experts in 4-bit FP4 (the V4 Base models are FP8). [The page on running DeepSeek](deepseek-7-running-deepseek.md) shows what that means for memory.

{{FIG:licenses|When each kind of weight license first appeared on a DeepSeek model: the DeepSeek License from October 2023, MIT from R1 in January 2025 and for the V3 line from V3-0324, Apache-2.0 for some specialised models from late 2025, and MIT for all of V4.}}

The DeepSeek License has more in its Attachment A than the two uses quoted in Part 1. It also forbids false information that harms others, discrimination, and fully automated decisions that harm people's legal rights. The governing law is the law of the People's Republic of China, with courts in Hangzhou.

A third license appeared in November 2025. DeepSeekMath-V2, DeepSeek-OCR 2, the Engram code and the DeepInfer engine use **Apache-2.0**. Like MIT, it allows commercial use and changes. It adds a patent license: each contributor lets you use the patents that their own contribution needs. You lose that license if you sue over patents in the same work. If you pass the work on, you must also mark the files you changed and keep the notices.

### Inference code: how to run the weights

Weights are only numbers. To get answers you need code that knows the model's shape. It must wire the layers, apply attention and route tokens to experts.

DeepSeek's practice here improved over time. For DeepSeek LLM 67B, no special code was needed: it has LLaMA's layout, and Hugging Face Transformers already ran it. For DeepSeekMoE and V2, DeepSeek shipped a `modeling_deepseek.py` file inside the Hugging Face repository.

For V3, DeepSeek published a short **reference implementation** in PyTorch, in the `inference/` folder of the GitHub repository. It has the model (`model.py`), a text generator, the FP8 kernels and a tool to convert FP8 weights to 16-bit. R1 uses the same code, because it has the same architecture. V3.2, V4 and V4.1 ship their own `inference/` folders inside the Hugging Face repositories.

V3.2, V4 and V4.1 also ship an `encoding/` folder. Most models describe their chat format as a small template file. DeepSeek ships Python code that turns a conversation into the exact prompt text, which the tokenizer then cuts into tokens, and later also the `deepseek-recipe` library in Rust and Python. If you write your own serving code, use this encoder; a home-made template can silently break tool calls or thinking mode.

Since October 2026 the V4.1-Flash repositories also ship a template file, `chat_template.jinja`. The card of V4.1-Flash-1214 says the file is "for reference only", and that the `encoding` code decides when the two differ.

Reference code is written to be read, not to be fast. In practice people run DeepSeek models with open engines such as vLLM, SGLang and llama.cpp, which add DeepSeek support, often on release day. The V4 paper explains why the reference code exists.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §3.1 · page 16
> [![The mega-kernel paragraph, with We have open-sourced the CUDA-based mega-kernel implementation named MegaMoE as a component of DeepGEMM highlighted](/img/deepseek/papers/p1-v4-megamoe.png)](/img/deepseek/papers/p1-v4-megamoe.png)
>
> **What it says:** the fused expert-parallel scheme "achieves 1.50 ~ 1.73x speedup for general inference workloads", and "We have open-sourced the CUDA-based mega-kernel implementation named MegaMoE as a component of DeepGEMM."
>
> **What it means:**
>
> A paper can describe a fast kernel in words, but other engineers then spend months rebuilding it. Here DeepSeek ships the kernel itself, inside its DeepGEMM library. Elsewhere the same paper says it gives "an open-source implementation to specify more details unambiguously" for its new attention.
>
> This is DeepSeek's habit in 2025 and 2026: release the code that runs and serves the model, sometimes before the engines catch up. The paper also says the scheme was tested on both NVIDIA GPUs and Huawei Ascend chips. That second platform matters for the infrastructure section below.

### Training code: what is missing

This is the column where the answer is almost always "no", so it needs to be exact.

DeepSeek has never released the code that pre-trains its main models, nor the reinforcement learning code that turned V3 into R1. The repositories for LLM, V2, V3, R1, V3.2, the vision models, Math and Prover hold usage examples, inference code, evaluation scripts and papers. None holds a training program for the model itself.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.2 · page 12
> [![The training framework paragraph, with HAI-LLM framework and crafted by our engineers from the ground up highlighted](/img/deepseek/papers/p1-v3-hai-llm.png)](/img/deepseek/papers/p1-v3-hai-llm.png)
>
> **What it says:** "The training of DeepSeek-V3 is supported by the HAI-LLM framework, an efficient and lightweight training framework crafted by our engineers from the ground up."
>
> **What it means:**
>
> HAI-LLM is DeepSeek's in-house training program. It splits V3 across 2,048 GPUs, schedules the work and saves checkpoints. It is not public. So even with the data, you could not repeat V3's training run as DeepSeek did; you would have to write that layer yourself.
>
> The paper does describe how the framework splits the work, for example 16-way pipeline parallelism and 64-way expert parallelism. Some building blocks are public too, as the infrastructure section shows. You get the bricks and the drawings, but not the building crane. In 2025 DeepSeek also wrote that its "training framework relies on PyTorch", the common open library.

There are three narrow exceptions, and none of them trains a main model:

1. **DeepSeek-Coder** ships a fine-tuning script (`finetune_deepseekcoder.py`). It adapts a finished Coder model to your own data; it does not pre-train.
2. **ESFT** (2024) ships full training code for its method, which fine-tunes only the experts that matter for a task, plus small task datasets.
3. **DeepSpec** (2026) ships training and evaluation code for the small draft models used in speculative decoding, such as DSpark. It does not train V4 itself.

### Training data: described, never shipped

The data is the most closed part. DeepSeek describes its data in its papers: the size, the languages, the share of code and maths, the filtering steps. It has never released a pre-training corpus.

| Model | Pre-training tokens (as stated in the paper or card) |
|---|---|
| DeepSeek LLM 67B | 2T, mainly English and Chinese |
| DeepSeek-Coder | 2T, 87% code |
| DeepSeek-V2 | 8.1T |
| DeepSeek-V3 | 14.8T |
| DeepSeek-V3.1 | V3 plus 840B tokens of long-context training |
| DeepSeek-V4 | more than 32T |
| DeepSeek-V4.1-Flash | 45T, text and images |

{{SK:d1_bars|In short: the pre-training data grew from 2 trillion tokens to 45 trillion in three years. Each bar is drawn to scale. The 45 trillion include images. None of this data was released.}}

The released datasets are small and special-purpose. One of them is training data: 27,503 synthetic Lean proofs from Prover-V1. The others are for tests: the ProverBench evaluation set, and the problems and code from V3.2's competition runs. None of them is the data that trained a main model.

There are also good reasons for the gap, and the R1 paper shows one of them.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1 · §3.1 · page 7
> [![The reward-model data paragraph, with publicly available open-source datasets or from users who have explicitly consented to share their data highlighted](/img/deepseek/papers/p1-r1-data.png)](/img/deepseek/papers/p1-r1-data.png)
>
> **What it says:** the prompts for the helpfulness reward model "are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement."
>
> **What it means:**
>
> Part of DeepSeek's training data comes from its own users. Even with their consent to use the data for training, publishing it would be a different matter. Web text has a similar problem: it holds copyrighted pages and personal details that a lab may use but cannot redistribute.
>
> This is why the Open Source AI Definition asks for "data information" and not for the raw data itself. By that standard the question becomes: is DeepSeek's description detailed enough to build "a substantially equivalent system"? Our reading is no. The papers give token counts and filtering ideas, but not the source lists, the filter code or the exact mixtures.

### Papers: the most open part

If the data is the most closed part, the papers are the most open. DeepSeek has published more than 30 technical papers since 2023, most of them on arXiv and free to read. Some, such as Fire-Flyer, the R1 paper (in *Nature*, September 2025) and the hardware lessons of V3 (ISCA 2025), went through peer review.

The papers are unusually detailed for a commercial lab. The V3 report gives the full training cost breakdown, the FP8 recipe and its failure modes. The V4 and V4.1 papers give layer-by-layer plans that match the `config.json` files exactly.

A few releases have no paper of their own. V3-0324, V3.1 and the two V4.1-Flash updates have only model cards and release notes. The V3.2-Exp report was published as a PDF in the GitHub repository, not on arXiv. The V4 report first lived on Hugging Face and later moved to arXiv.

The V3 paper ends with a line that explains why DeepSeek publishes so much.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §6 · page 35
> [![The conclusion, with DeepSeek consistently adheres to the route of open-source models with longtermism highlighted](/img/deepseek/papers/p1-v3-longtermism.png)](/img/deepseek/papers/p1-v3-longtermism.png)
>
> **What it says:** "DeepSeek consistently adheres to the route of open-source models with longtermism, aiming to steadily approach the ultimate goal of AGI".
>
> **What it means:**
>
> "Longtermism" appears in DeepSeek's first paper title, its release notes and its V4 announcement. The bet seems to be that sharing ideas brings more back, in bug fixes, engine support and reputation, than it costs. The papers and weights fit that bet, and they cost DeepSeek little once the model is trained.
>
> Note the words, though: "open-source models". DeepSeek uses "open source" in the everyday sense of "downloadable". By the OSI definition, its models are not open source AI; they are what this series calls open weights. Both statements can be true; they use one word with two meanings.

## The open infrastructure

The most surprising part of DeepSeek's openness is not a model at all. It is the low-level software that makes training and serving fast.

In the last week of February 2025, DeepSeek held an **Open Source Week**: "we'll open-source 5 repos, one daily drop". It released, among others:

| Day | Repository | What it does |
|---|---|---|
| 1 | FlashMLA | Fast MLA attention kernel for decoding on Hopper GPUs |
| 2 | DeepEP | Sends tokens between GPUs for expert parallelism |
| 3 | DeepGEMM | Fast FP8 matrix multiplication for dense and MoE layers |
| 4 | DualPipe, EPLB, profile-data | V3's training pipeline schedule, the expert load balancer for serving, and real profiling traces |
| 5 | 3FS, smallpond | The Fire-Flyer file system and a data processing tool on top of it |
| 6 | A design note | How DeepSeek serves V3 and R1 in production |

> [!DEFINITION] Expert parallelism
> **Expert parallelism** spreads the experts of one MoE layer across many GPUs. Each token travels to the GPUs that hold its chosen experts and back. DeepEP does this travel; [Beyond one GPU](llm-inference-7-beyond-one-gpu.md) on this site explains the idea.

These are parts of the real systems behind V3 and R1, not demos. DualPipe is a piece of the training: it is the pipeline schedule of V3's training run. EPLB is a piece of the serving: it copies the busiest experts to more GPUs. The full training program still stays closed.

{{FIG:infra|DeepSeek's open infrastructure in five layers. Open Source Week in February 2025 released the storage, kernel, communication and balancing pieces. Later releases added serving (DeepInfer, DeepSpec, a demo chat client), more kernels (TileKernels, DeepSelect) and ports to Huawei Ascend chips.}}

The newer releases fill the gaps. **TileKernels** (April 2026) holds kernels for MoE routing, FP8 and FP4 quantization, Engram and mHC, V4's wider residual stream ([the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md)). Its README says: "All of these kernels have already been used in our internal training and inference workloads." **DeepSpec** (June 2026) trains the draft models for speculative decoding. **DeepSelect** (September 2026) holds the top-k selection kernels for sparse attention.

**DeepGEMM-Ascend** and **DeepEP-Ascend** (September 2026) port the main libraries to Huawei's Ascend 950 chips. That fits DeepSeek's own statement that the December 2026 model was trained on both NVIDIA and Ascend chips. The newest public repository on 1 January 2027 is **chat-demo** (November 2026), a demo chat client built on the API.

### The inference engine: a reversal

One release shows how DeepSeek's position moved. In April 2025 it published a note called "The Path to Open-Sourcing the DeepSeek Inference Engine". It said its engine was "based on an early fork of vLLM from over a year ago", heavily changed and tied to internal tools. So DeepSeek decided not to release it. It chose to give features to the open engines vLLM and SGLang.

Eighteen months later, on 16 October 2026, DeepSeek released **DeepInfer** under Apache-2.0. Its README calls it "the high-performance inference framework that powers DeepSeek's large-scale production services". The release has limits. It supports one model, V4.1-Flash, on NVIDIA SM100 (Blackwell) GPUs and Ascend 950 chips, for offline inference only.

It leaves out "A KV cache system", the split between prefill and decode machines, and load balancing across replicas. The engine itself can run across many GPUs and machines. So you get the engine, but not the whole service around it. The README still lists these limits on 1 January 2027; an update of 28 November 2026 made the engine faster but did not add models. [The page on DeepInfer](deepseek-9-deepinfer.md) reads the engine in detail.

## Open weights or open source? A scorecard

Now apply the OSI definition to DeepSeek's newest main model, V4.1-Flash, one requirement at a time.

| OSI requirement | What DeepSeek provides | Our reading |
|---|---|---|
| Parameters under open terms | Full weights, MIT | Yes |
| Code to run the system | Reference inference code, encoder, DeepInfer, kernels | Yes |
| Code to train the system | Not released; some kernels and balancers are | No |
| Code to process and filter data | Not released | No |
| Data information detailed enough to rebuild | Token counts and methods in the paper | No |

Three lines of five say no. So the models are open weights, not open source AI by this definition.

{{SK:d1_balance|In short: four things are public and three stay in-house. With the public side you can use and change a model. Without the other side you cannot make it again.}}

## The API: what DeepSeek serves, and at what price

DeepSeek also sells access to its models through an API, a web service that programs can call. The API follows the OpenAI request format at `https://api.deepseek.com`. Since V3.1 (August 2025) it also accepts the Anthropic request format at `https://api.deepseek.com/anthropic`.

> [!DEFINITION] Context caching (cache hit and cache miss)
> Many requests start with the same text, such as a long system prompt. The server can keep the work it did on that text and reuse it. Tokens served from this store are a **cache hit** and cost much less. New tokens are a **cache miss**. DeepSeek launched context caching on disk in August 2024.

### Which model is behind each name

The model names in the API do not always match the model names on Hugging Face, and they changed often.

| From | Name | Model behind it |
|---|---|---|
| May 2024 | `deepseek-chat`, `deepseek-coder` | V2, then V2-0628 and Coder-V2 |
| Sep 2024 | `deepseek-chat` | V2.5, then V2.5-1210 |
| Dec 2024 | `deepseek-chat` | V3, then V3-0324 (March 2025) |
| Jan 2025 | `deepseek-reasoner` | R1, then R1-0528 (May 2025) |
| Aug 2025 | `deepseek-chat` and `deepseek-reasoner` | V3.1 without and with thinking, then Terminus, V3.2-Exp and V3.2 |
| Apr 2026 | `deepseek-v4-flash`, `deepseek-v4-pro` | V4 preview; the old names route to V4-Flash and retire on 24 July 2026 |
| Jul, Aug 2026 | same | V4-Flash-0731, V4-Pro-0813 |
| Sep 2026 | `deepseek-flash` | V4.1-Flash; V4-Flash names route here |
| Oct 2026 | `deepseek-flash`, `deepseek-v4-pro` | V4.1-Flash-1017 and V4-Pro-0813 |
| 14 Dec 2026 (now) | `deepseek-flash`, `deepseek-v4-pro` | V4.1-Flash-1214 and V4-Pro-0813 |

In September 2026 DeepSeek first said that V4-Pro requests would move to V4.1-Flash. It then changed its mind: "we have decided to continue providing API services for DeepSeek V4 Pro after September 14, 2026". So two models are served today.

We read the live "Models & Pricing" page on 1 January 2027. Both models have a context of 1M tokens and a maximum output of 384K tokens. Only `deepseek-flash` reads images. The old names `deepseek-v4-flash` and `deepseek-v4-flash-vision-exp` still work, but the server answers them with V4.1-Flash-1214.

The API also grew beyond the model. On 13 November 2026 DeepSeek opened the tools of its own chat app to developers: web search, file input, URL reading, OCR and speech. On 25 December it added image search.

### How a bill is counted

The bill for calling a model has three kinds of tokens. Each kind has its own price for one million tokens. The tools have separate prices: a direct call to the Search API costs $0.75 per 1,000 requests, for example. A search that the model itself starts on the server adds only its tokens.

$$
C = \frac{T_{\text{hit}}\, p_{\text{hit}} + T_{\text{miss}}\, p_{\text{miss}} + T_{\text{out}}\, p_{\text{out}}}{10^{6}}
$$

$$C$$ is the cost in dollars. $$T_{\text{hit}}$$ is the number of input tokens that were a cache hit. $$T_{\text{miss}}$$ is the number of input tokens that were a cache miss. $$T_{\text{out}}$$ is the number of output tokens, and the tokens of the thinking text count too. Each $$p$$ is the price of one million tokens of that kind. The division by $$10^{6}$$ turns "per million tokens" into "per token".

The rule is DeepSeek's: the [pricing page](https://api-docs.deepseek.com/quick_start/pricing) says "the expense = number of tokens × price". We wrote it out for the three kinds of tokens. If you forget the first term's low price, you overestimate the bill of an agent, which sends the same context again and again.

A tiny example: one job reads 2 million new tokens and writes 1 million. With an input price of $0.30 and an output price of $1.20, the cost is $$(2{,}000{,}000 \times 0.30 + 1{,}000{,}000 \times 1.20) / 10^{6} = 0.60 + 1.20 = \$1.80$$.

Now a real case, with the peak prices of `deepseek-flash`, as listed on 1 January 2027. Say an app sends 10,000 requests a day. Each request has 2,000 input tokens, of which 1,500 are a cached system prompt, and 500 output tokens. Per day that is 15M cache-hit tokens, 5M cache-miss tokens and 5M output tokens.

The bill is $$15 \times 0.006 + 5 \times 0.30 + 5 \times 1.20 = 0.09 + 1.50 + 6.00 = \$7.59$$ per day. This is the bill if every request comes in peak hours. At off-peak hours it would be half, about $3.80. The 1,500 hits are an assumption, because the cache is "best-effort". With no hit at all, the day costs $$20 \times 0.30 + 5 \times 1.20 = \$12.00$$.

In this example output is most of the bill, and the cached prompt costs almost nothing. An app that reads long new documents and writes little would pay mostly for input.

### Prices over time

All prices below are in US dollars per one million tokens. They come from DeepSeek's pricing page and its archived copies.

{{FIG:prices|DeepSeek API prices per million tokens from November 2024 to 1 January 2027. The default model's output price rose with V3 and V3.1, fell to $0.42 with V3.2-Exp and to $0.28 with V4-Flash, and is $1.20 at peak for V4.1-Flash. The premium line is R1, then V4-Pro, drawn first at its discounted price of $0.87. The dashed parts are not confirmed, because we found no archived price page.}}

| From | Model | Input, cache hit | Input, cache miss | Output |
|---|---|---|---|---|
| Nov 2024 (earliest capture) | V2.5 | $0.014 | $0.14 | $0.28 |
| 26 Dec 2024 to 8 Feb 2025 | V3, at V2's prices | $0.014 | $0.14 | $0.28 |
| 20 Jan 2025 | R1 | $0.14 | $0.55 | $2.19 |
| 8 Feb 2025 | V3 | $0.07 | $0.27 | $1.10 |
| 5 Sep 2025 | V3.1, one price for both modes | $0.07 | $0.56 | $1.68 |
| 29 Sep 2025 | V3.2-Exp (and V3.2 from December) | $0.028 | $0.28 | $0.42 |
| 24 Apr 2026 | V4-Flash | $0.028 | $0.14 | $0.28 |
| 24 Apr 2026 | V4-Pro, list price | $0.145 | $1.74 | $3.48 |
| 26 Apr 2026 | V4-Pro, the price with 75% off (made permanent on 22 May) | $0.003625 | $0.435 | $0.87 |
| 16 Aug 2026, peak | V4-Flash-0731 | $0.014 | $0.44 | $1.32 |
| 16 Aug 2026, peak (still the price on 1 Jan 2027) | V4-Pro-0813 | $0.044 | $1.32 | $3.96 |
| 10 Sep 2026, peak (still the price on 1 Jan 2027) | V4.1-Flash (`deepseek-flash`) | $0.006 | $0.30 | $1.20 |

The 24 April 2026 rows show the launch prices. Two days later, on 26 April 2026, DeepSeek cut every cache-hit price to one tenth, so the V4-Flash cache hit became $0.0028. V4-Pro was sold at 75% off from 25 April, [one day after its launch](https://www.ithome.com/0/943/528.htm). On 22 May DeepSeek wrote "We are making our discount permanent!", but the price list of August replaced that price. From 16 August 2026, prices have a peak and an off-peak level: "Off-peak rates are half of the peak rates". Peak hours are 01:00 to 04:00 and 06:00 to 10:00 UTC from Monday to Friday, except on Chinese public holidays. An earlier off-peak discount (16:30 to 00:30 UTC) ran in 2025 and ended on 5 September 2025.

The two October and December updates of V4.1-Flash did not change the price. The change log of 14 December 2026 says "The API calling method and pricing remain unchanged".

> [!WARNING] Prices change often
> DeepSeek changed prices at least eight times in two years, both up and down. One gap is also open: we found no archived pricing page between late May and mid-August 2026. So we cannot confirm that V4 prices stayed the same in that window. Always read the live pricing page before you plan a budget.

> [!TAKEAWAYS]
> - Weights: every main model is downloadable. The DeepSeek License covered them until the first V3; MIT covers R1 and every main model from V3-0324 on; some side models use Apache-2.0.
> - Inference code: reference PyTorch code from V3 on, a prompt encoder from V3.2 on, and open engines such as vLLM, SGLang and llama.cpp.
> - Training code and data: never released for a main model. The exceptions are a Coder fine-tuning script, ESFT and DeepSpec.
> - Infrastructure: FlashMLA, DeepEP, DeepGEMM, DualPipe, EPLB and 3FS since February 2025, and DeepInfer since October 2026, for V4.1-Flash and offline inference only.
> - A bill is tokens times price for three kinds of tokens: cache hit, cache miss and output. A cached token costs far less than a new one.
> - On 1 January 2027 the API serves `deepseek-flash` (V4.1-Flash-1214, $0.30 input and $1.20 output per million tokens at peak) and `deepseek-v4-pro` (V4-Pro-0813); off-peak prices are half.

**Next:** [The V3 architecture](deepseek-2-the-v3-architecture.md) opens the model that most of this catalog is built on. It covers many small experts, latent attention and load balancing without an extra loss. It also counts exactly where V3's 671 billion parameters live.

## References

1. DeepSeek-AI. [*DeepSeek LLM: Scaling Open-Source Language Models with Longtermism*](https://arxiv.org/abs/2401.02954). 2024.
2. DeepSeek-AI. [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434). 2024.
3. DeepSeek-AI. [*Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning*](https://arxiv.org/abs/2408.14158). SC24, 2024.
4. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024.
5. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. Nature version: [*DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*](https://www.nature.com/articles/s41586-025-09422-z), Nature 645, 2025.
6. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
7. DeepSeek-AI. [*DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*](https://arxiv.org/abs/2606.19348). 2026.
8. DeepSeek-AI. [*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*](https://arxiv.org/abs/2609.19969). 2026.
9. Model weights and cards: [deepseek-ai on Hugging Face](https://huggingface.co/deepseek-ai); code: [deepseek-ai on GitHub](https://github.com/deepseek-ai); the [DeepSeek License Agreement](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/LICENSE-MODEL); the [R1 model card](https://huggingface.co/deepseek-ai/DeepSeek-R1); the [V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
10. Infrastructure: [open-infra-index](https://github.com/deepseek-ai/open-infra-index) (Open Source Week and the inference engine note), [DeepInfer](https://github.com/deepseek-ai/DeepInfer), [TileKernels](https://github.com/deepseek-ai/TileKernels), [DeepSpec](https://github.com/deepseek-ai/DeepSpec), [chat-demo](https://github.com/deepseek-ai/chat-demo).
11. API: [change log](https://api-docs.deepseek.com/updates), [pricing](https://api-docs.deepseek.com/quick_start/pricing), [V3-0324 release note](https://api-docs.deepseek.com/news/news250325), [V4.1-Flash release note](https://api-docs.deepseek.com/news/news260910), [V4.1-Flash-1214 release note](https://api-docs.deepseek.com/news/news261214). The V4-Pro discount: [DeepSeek's channel, 22 May 2026](https://t.me/s/deepseek_ai?before=81) and [Engadget's report with the prices](https://www.engadget.com/2180062/deepseek-permanently-reduces-the-price-of-its-flagship-v4-model-by-75-percent/). Read on 1 January 2027.
12. Open Source Initiative. [*The Open Source AI Definition 1.0*](https://opensource.org/ai/open-source-ai-definition). 2024.
13. SemiAnalysis. [*DeepSeek Debates*](https://semianalysis.com/2025/01/31/deepseek-debates/). 2025 (third-party estimate, cited only as such).
