---
title: "The R1 Pipeline: Four Stages"
description: "How R1-Zero's raw skill became DeepSeek-R1: a cold start, reasoning RL with a language reward, rejection sampling into 800k examples, and a last RL stage. We run each idea in Python."
part: 5
covers: "§2.3, §2.3.1 to §2.3.4"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, rejection-sampling, sft, reward-model]
---

R1-Zero could reason, but its thinking was often hard to read, and it switched between English and Chinese in the middle of a thought. Section 2.3 is the recipe that kept the skill and fixed the rest, in four stages and two pages of text.

<figure class="fig"><svg viewBox="0 0 840 300" role="img" aria-label="The four stages of DeepSeek-R1: cold-start SFT, reasoning RL, rejection sampling with SFT on 800k samples, and RL for all scenarios."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="43.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="105.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="105.0" y1="48.0" x2="105.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-ghost" x="463.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="525.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="525.0" y1="48.0" x2="525.0" y2="88.0" marker-end="url(#ah)"/><text class="t-muted" x="595.0" y="72.0" text-anchor="start">a fresh start</text><rect class="box" x="15.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="27.0" y="116.0" text-anchor="start">1  Cold start</text><text class="t-note" x="27.0" y="140.0" text-anchor="start">SFT of V3-Base on</text><text class="t-note" x="27.0" y="158.0" text-anchor="start">thousands of long</text><text class="t-note" x="27.0" y="176.0" text-anchor="start">readable CoT examples</text><line class="grid" x1="25.0" y1="190.0" x2="185.0" y2="190.0"/><text class="t-tick" x="27.0" y="212.0" text-anchor="start">no reward (SFT)</text><line class="edge" x1="197.0" y1="158.0" x2="222.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="225.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="237.0" y="116.0" text-anchor="start">2  Reasoning RL</text><text class="t-note" x="237.0" y="140.0" text-anchor="start">GRPO, as for R1-Zero</text><text class="t-note" x="237.0" y="158.0" text-anchor="start">maths, code, science,</text><text class="t-note" x="237.0" y="176.0" text-anchor="start">logic prompts</text><line class="grid" x1="235.0" y1="190.0" x2="395.0" y2="190.0"/><text class="t-tick" x="237.0" y="212.0" text-anchor="start">rules + language</text><line class="edge-dim" x1="407.0" y1="158.0" x2="432.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="435.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="447.0" y="116.0" text-anchor="start">3  Rejection sampling</text><text class="t-note" x="447.0" y="140.0" text-anchor="start">600k reasoning +</text><text class="t-note" x="447.0" y="158.0" text-anchor="start">200k non-reasoning</text><text class="t-note" x="447.0" y="176.0" text-anchor="start">= 800k; SFT of V3-Base</text><line class="grid" x1="445.0" y1="190.0" x2="605.0" y2="190.0"/><text class="t-tick" x="447.0" y="212.0" text-anchor="start">filters, 2 epochs</text><line class="edge" x1="617.0" y1="158.0" x2="642.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="645.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="657.0" y="116.0" text-anchor="start">4  RL, all scenarios</text><text class="t-note" x="657.0" y="140.0" text-anchor="start">reasoning: rules</text><text class="t-note" x="657.0" y="158.0" text-anchor="start">general: reward</text><text class="t-note" x="657.0" y="176.0" text-anchor="start">models</text><line class="grid" x1="655.0" y1="190.0" x2="815.0" y2="190.0"/><text class="t-tick" x="657.0" y="212.0" text-anchor="start">helpful + harmless</text><text class="t-muted" x="420.0" y="246.0" text-anchor="middle">its answers, not its weights</text><line class="edge" x1="735.0" y1="226.0" x2="735.0" y2="258.0" marker-end="url(#ah)"/><rect class="box-1" x="680.0" y="260.0" width="110.0" height="32.0" rx="8"/><text class="t-s1" x="735.0" y="281.0" text-anchor="middle">DeepSeek-R1</text></svg><figcaption>The whole recipe of §2.3. DeepSeek-V3-Base enters twice: at stage 1, and again at stage 3. The dashed arrow carries data, not weights.</figcaption></figure>

## The pipeline in one paragraph {§1}

The introduction gives the whole recipe before §2.3 explains it. Read it once now, so the four stages below have a place to go.

> [!PAPER] · §1 · page 3
> [![The introduction: R1 begins with thousands of cold-start data to fine-tune DeepSeek-V3-Base, then reasoning-oriented RL like R1-Zero, then new SFT data through rejection sampling on the RL checkpoint, combined with supervised data from DeepSeek-V3, to retrain DeepSeek-V3-Base, then an additional RL process with prompts from all scenarios](/img/papers/deepseek-r1/p5-intro-pipeline.png)](/img/papers/deepseek-r1/p5-intro-pipeline.png)
>
> **What it says:** "we begin by collecting thousands of cold-start data to fine-tune the DeepSeek-V3-Base model." Then "reasoning-oriented RL like DeepSeek-R1-Zero." Near convergence, "we create new SFT data through rejection sampling on the RL checkpoint", add data from DeepSeek-V3, "and then retrain the DeepSeek-V3-Base model." Last, "an additional RL process, taking into account prompts from all scenarios."
>
> **What it means:**
>
> Think of a music student. First a teacher shows a few clean examples of how a good solo sounds. Then the student practises alone for months, with a tuner that says only right or wrong. Then the student records hundreds of takes, keeps the best ones, and a new student learns from that tape. Last, the new student plays in front of an audience and learns what people like.
>
> Those are the four stages. Two of them are supervised fine-tuning (SFT): the model copies examples. Two of them are reinforcement learning (RL): the model tries, gets a score and changes. The order matters, and one word in the paragraph matters most: "retrain". The third stage does not continue from the RL model. It starts again from the base model.

> [!PAPER] · §1.1 · page 4
> [![The contributions: the pipeline incorporates two RL stages aimed at discovering improved reasoning patterns and aligning with human preferences, as well as two SFT stages that serve as the seed for the model's reasoning and non-reasoning capabilities](/img/papers/deepseek-r1/p5-two-and-two.png)](/img/papers/deepseek-r1/p5-two-and-two.png)
>
> **What it says:** "two RL stages aimed at discovering improved reasoning patterns and aligning with human preferences, as well as two SFT stages that serve as the seed for the model's reasoning and non-reasoning capabilities."
>
> **What it means:**
>
> The sentence gives each stage a job. The SFT stages plant seeds: they put a behaviour into the model by example. The RL stages grow what was planted: one grows reasoning, the other grows good manners with people.
>
> This division is the main design idea of the section. SFT is cheap and fast but can only copy what is in the data. RL can find new behaviour, but it needs a starting point where good answers already happen sometimes. So the recipe switches between the two, and each one prepares the ground for the next.

## Two questions after R1-Zero {§2.3}

[Part 4](part-4-r1-zero-and-the-aha-moment.md) ended with R1-Zero's two problems: poor readability and language mixing. Section 2.3 opens with two questions that come straight from them.

> [!PAPER] · §2.3 · page 9
> [![Section 2.3: two natural questions arise: can reasoning performance be further improved or convergence accelerated by incorporating a small amount of high-quality data as a cold start, and how can we train a user-friendly model that produces clear and coherent Chains of Thought and strong general capabilities; the pipeline consists of four stages](/img/papers/deepseek-r1/p5-two-questions.png)](/img/papers/deepseek-r1/p5-two-questions.png)
>
> **What it says:** Question 1: "Can reasoning performance be further improved or convergence accelerated by incorporating a small amount of high-quality data as a cold start?" Question 2: "How can we train a user-friendly model that not only produces clear and coherent Chains of Thought (CoT) but also demonstrates strong general capabilities?" The answer is a pipeline of "four stages".
>
> **What it means:**
>
> The first question is about speed and score. R1-Zero needed thousands of RL steps to climb from 15.6% to 71.0% on AIME (Part 4). Could a small push at the start make the climb shorter or higher?
>
> The second question is about people. A model that thinks well but writes a mix of two languages, with no structure, is a research result, not a product. People also ask for emails, stories and translations, not only maths. R1-Zero never trained on those.
>
> Note the order of the answer. Stages 1 and 2 answer the first question. Stages 3 and 4 answer the second. Keep this split in mind; it explains why stage 3 changes so much.

The later long version of the paper (arXiv v2, January 2026, the text behind the Nature article) draws the same pipeline as a picture. It also names the checkpoints between the stages: Dev-1, Dev-2 and Dev-3. We use these names in this part.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · Figure 2 · page 6
> [![Figure 2 of the long version: R1-Zero samples reasoning data that is filtered and refined by DeepSeek-V3 and humans; SFT of V3-Base on cold-start long CoT gives R1 Dev-1; RL with rule-based reward and language consistency gives Dev-2; Dev-2 samples reasoning data and DeepSeek-V3 gives non-reasoning data; SFT of a fresh V3-Base gives Dev-3; RL with rule-based and preference reward on diverse prompts gives R1](/img/papers/deepseek-r1/p5-long-figure2.png)](/img/papers/deepseek-r1/p5-long-figure2.png)
>
> **What it says:** "The multi-stage pipeline of DeepSeek-R1." The models Dev1, Dev2 and Dev3 "represent intermediate checkpoints within this pipeline."
>
> **What it means:**
>
> Follow the purple boxes; they are models. DeepSeek-V3-Base appears three times. The first copy becomes R1-Zero. The second copy is fine-tuned on cold-start data and becomes Dev-1, and RL turns Dev-1 into Dev-2. The third copy is fine-tuned on data that Dev-2 and DeepSeek-V3 wrote, and becomes Dev-3. The last RL stage turns Dev-3 into R1.
>
> The figure also shows where the cold-start data came from: R1-Zero itself, filtered and then refined by DeepSeek-V3 and people. So R1-Zero was not a dead end. It was the first teacher of R1.

## Stage 1: Cold start {§2.3.1}

<figure class="fig"><svg viewBox="0 0 840 300" role="img" aria-label="The four stages of DeepSeek-R1: cold-start SFT, reasoning RL, rejection sampling with SFT on 800k samples, and RL for all scenarios; stage 1 is highlighted."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="43.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="105.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="105.0" y1="48.0" x2="105.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-ghost" x="463.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="525.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="525.0" y1="48.0" x2="525.0" y2="88.0" marker-end="url(#ah)"/><text class="t-muted" x="595.0" y="72.0" text-anchor="start">a fresh start</text><rect class="box-on" x="15.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-on" x="27.0" y="116.0" text-anchor="start">1  Cold start</text><text class="t-note" x="27.0" y="140.0" text-anchor="start">SFT of V3-Base on</text><text class="t-note" x="27.0" y="158.0" text-anchor="start">thousands of long</text><text class="t-note" x="27.0" y="176.0" text-anchor="start">readable CoT examples</text><line class="grid" x1="25.0" y1="190.0" x2="185.0" y2="190.0"/><text class="t-tick" x="27.0" y="212.0" text-anchor="start">no reward (SFT)</text><line class="edge" x1="197.0" y1="158.0" x2="222.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="225.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="237.0" y="116.0" text-anchor="start">2  Reasoning RL</text><text class="t-note" x="237.0" y="140.0" text-anchor="start">GRPO, as for R1-Zero</text><text class="t-note" x="237.0" y="158.0" text-anchor="start">maths, code, science,</text><text class="t-note" x="237.0" y="176.0" text-anchor="start">logic prompts</text><line class="grid" x1="235.0" y1="190.0" x2="395.0" y2="190.0"/><text class="t-tick" x="237.0" y="212.0" text-anchor="start">rules + language</text><line class="edge-dim" x1="407.0" y1="158.0" x2="432.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="435.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="447.0" y="116.0" text-anchor="start">3  Rejection sampling</text><text class="t-note" x="447.0" y="140.0" text-anchor="start">600k reasoning +</text><text class="t-note" x="447.0" y="158.0" text-anchor="start">200k non-reasoning</text><text class="t-note" x="447.0" y="176.0" text-anchor="start">= 800k; SFT of V3-Base</text><line class="grid" x1="445.0" y1="190.0" x2="605.0" y2="190.0"/><text class="t-tick" x="447.0" y="212.0" text-anchor="start">filters, 2 epochs</text><line class="edge" x1="617.0" y1="158.0" x2="642.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="645.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="657.0" y="116.0" text-anchor="start">4  RL, all scenarios</text><text class="t-note" x="657.0" y="140.0" text-anchor="start">reasoning: rules</text><text class="t-note" x="657.0" y="158.0" text-anchor="start">general: reward</text><text class="t-note" x="657.0" y="176.0" text-anchor="start">models</text><line class="grid" x1="655.0" y1="190.0" x2="815.0" y2="190.0"/><text class="t-tick" x="657.0" y="212.0" text-anchor="start">helpful + harmless</text><text class="t-muted" x="420.0" y="246.0" text-anchor="middle">its answers, not its weights</text><line class="edge" x1="735.0" y1="226.0" x2="735.0" y2="258.0" marker-end="url(#ah)"/><rect class="box-1" x="680.0" y="260.0" width="110.0" height="32.0" rx="8"/><text class="t-s1" x="735.0" y="281.0" text-anchor="middle">DeepSeek-R1</text><text class="t-on" x="105.0" y="84.0" text-anchor="middle">you are here</text></svg><figcaption>Stage 1 fine-tunes DeepSeek-V3-Base on a few thousand long, readable chains of thought. There is no reward yet; the model copies examples.</figcaption></figure>

### Why RL from a raw base model starts badly

The paper says R1 avoids "the early unstable cold start phase of RL training from the base model". To see why that phase is unstable, recall how GRPO learns ([Part 2](part-2-grpo.md)). For each question it samples a group of answers and scores them. Each answer's advantage is its reward minus the group mean, divided by the group's standard deviation.

Now think of a base model at step 0. It was trained to continue web text, not to answer in a format. Most of its answers to a hard question are wrong, or they never close the `</think>` tag. If every answer in a group gets reward 0, then every answer equals the mean. Every advantage is 0, and the group teaches nothing. The model learns only from the rare groups where at least one answer is right.

So the first part of training is slow and noisy. The few useful signals come from lucky answers, and the model's style drifts in whatever direction those lucky answers point. R1-Zero lived through this phase. Its odd style (mixed languages, no summary) may be partly a memory of it. That is our reading, not a claim of the paper.

The name comes from engines. A cold engine is hard to start, so old diesel engines have a glow plug that heats the chamber first. A gas heater has a pilot light: a small flame that is always on, so the main burner lights at once. The cold-start data is R1's pilot light. A few thousand good examples make sure that, from the first RL step, some answers in each group are already readable and right.

> [!DEFINITION] Cold-start data
> A small set of high-quality examples used to fine-tune a model before reinforcement learning starts. For R1 it is "thousands" of long chains of thought in a readable format. The term is borrowed from engines (and from recommender systems, where a new user with no history is a "cold start").

> [!PAPER] · §2.3.1 · page 9
> [![Section 2.3.1: unlike R1-Zero, to prevent the early unstable cold start phase of RL training from the base model, for R1 we construct and collect a small amount of long CoT data to fine-tune the model as the initial RL actor](/img/papers/deepseek-r1/p5-cold-why.png)](/img/papers/deepseek-r1/p5-cold-why.png)
>
> **What it says:** "to prevent the early unstable cold start phase of RL training from the base model, for DeepSeek-R1 we construct and collect a small amount of long CoT data to fine-tune the model as the initial RL actor."
>
> **What it means:**
>
> "Actor" is the RL word for the model that acts: the policy that writes answers. "Initial RL actor" means the model that RL starts from. For R1-Zero, that was the raw base model. For R1, it is the base model after a short SFT on the cold-start data.
>
> Note the word "long". The examples are not short worked solutions from a textbook. They are long chains of thought, with checks and second tries, like the ones R1-Zero learned to write. The goal is to keep R1-Zero's way of thinking and give it a clean shape.

> [!PAPER] · §2.3.1 · page 9
> [![The four ways to collect cold-start data: few-shot prompting with a long CoT as an example, directly prompting models to generate detailed answers with reflection and verification, gathering DeepSeek-R1-Zero outputs in a readable format, and refining the results through post-processing by human annotators; thousands of cold-start data fine-tune DeepSeek-V3-Base](/img/papers/deepseek-r1/p5-cold-ways.png)](/img/papers/deepseek-r1/p5-cold-ways.png)
>
> **What it says:** "we have explored several approaches: using few-shot prompting with a long CoT as an example, directly prompting models to generate detailed answers with reflection and verification, gathering DeepSeek-R1-Zero outputs in a readable format, and refining the results through post-processing by human annotators." Then: "we collect thousands of cold-start data to fine-tune the DeepSeek-V3-Base".
>
> **What it means:**
>
> The four ways are four sources of examples, from cheap to expensive:
>
> 1. **Few-shot prompting.** Show a model one long chain of thought, then ask a new question. The model copies the style.
> 2. **Direct prompting.** Ask a model in words to answer in detail, to reflect and to verify its steps.
> 3. **R1-Zero's own outputs.** Take the answers R1-Zero wrote, and keep the ones that are already readable.
> 4. **Human post-processing.** People clean up the results: fix the language, cut repeats, add a summary.
>
> "Thousands" is a small number for a model of 671 billion parameters. DeepSeek-V3's own SFT set had 1.5 million examples (DeepSeek-V3 report, §5.1). This stage does not teach reasoning. It teaches a shape for reasoning that the model can already do.

The later long version describes the recipe in more detail. The words below are from that version, not from v1.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · §B.3.2 · page 21
> [![The cold-start recipe of the long version: thousands of prompts, multiple reasoning trajectories from R1-Zero at temperature 1.0, keep only those with correct final answers and a readable format, sympy for maths, repetition detection and language-mixing filtering, then DeepSeek-V3 refines the reasoning and summaries, with the instruction to translate the thinking process to the same language as the question](/img/papers/deepseek-r1/p5-long-cold-recipe.png)](/img/papers/deepseek-r1/p5-long-cold-recipe.png)
>
> **What it says:** "we generate multiple reasoning trajectories using DeepSeek-R1-Zero with a relatively high temperature of 1.0." They "retain only those with correct final answers and a readable format", use "sympy" to compare maths answers, and apply "repetition detection and language-mixing filtering". DeepSeek-V3 then refines the text, with the instruction "Translate the thinking process to the same language as the question."
>
> **What it means:**
>
> This is a small version of stage 3, run before stage 1. R1-Zero writes many answers; a program keeps the correct ones; filters throw out the messy ones; a strong chat model rewrites what is left. The cold start is mostly R1-Zero's own thinking, cleaned and translated.
>
> The same appendix adds a reason that v1 does not give. The motivation is "primarily product-driven": people find a first-person thinking style ("I") easier to follow than R1-Zero's "we". The authors also warn that this human style "may elicit unwarranted trust" and that it reflects their design, not human-like intelligence.

### The readable format

> [!PAPER] · §2.3.1 · page 10
> [![The readability advantage: R1-Zero responses may mix multiple languages or lack markdown formatting; the cold-start data includes a summary at the end of each response and filters out responses that are not reader-friendly; the output format is |special_token|<reasoning_process>|special_token|<summary>](/img/papers/deepseek-r1/p5-readability.png)](/img/papers/deepseek-r1/p5-readability.png)
>
> **What it says:** R1-Zero's responses "may mix multiple languages or lack markdown formatting". The cold-start data has "a summary at the end of each response" and the authors "filters out responses that are not reader-friendly". The format is "|special_token|<reasoning_process>|special_token|<summary>".
>
> **What it means:**
>
> The format has two parts with a marker before each. The first part is the reasoning: long, with false starts and checks. The second part is the summary: short, clean, written for the person who asked. A reader can skip the reasoning and read only the summary.
>
> The paper hides the name of the special token. The released models show it: it is `<think>` before the reasoning and `</think>` after it. R1-Zero's template (Part 3) had `<think>` and `<answer>` tags written in plain text. R1 keeps the thinking tag and drops the answer tag: the summary is simply everything after `</think>`.

We can see this format in the released model. The chat template of DeepSeek-R1-Distill-Qwen-1.5B is a short Jinja program inside its tokenizer. We rewrote it in Python and compared the two on a two-turn chat.

**Method 1: our own function.**

```python
def r1_prompt(messages, add_generation_prompt=False):
    """Build the prompt text the way the released template does (system, user and assistant turns; no tools)."""
    system = ''.join(m['content'] for m in messages if m['role'] == 'system')
    out = BOS + system                                       # the system text goes first, with no tag
    for m in messages:
        if m['role'] == 'user':
            out += USER + m['content']
        elif m['role'] == 'assistant':
            content = m['content'].split('</think>')[-1]    # an old answer keeps only its summary
            out += ASSISTANT + content + EOS
    if add_generation_prompt:
        out += ASSISTANT + '<think>\n'                       # the model's turn opens its thinking
    return out
```

**Method 2: the tokenizer's template.** We call `tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)` on the same chat. The first answer in the chat has a thinking part and a summary. The output (`results/r1_part5_template_stdout.txt`):

```text
Method 1 (our function):
'<｜begin▁of▁sentence｜><｜User｜>What is 15% of 80?<｜Assistant｜>\n\nThe answer is **12**.<｜end▁of▁sentence｜><｜User｜>And 15% of 60?<｜Assistant｜><think>\n'
Method 2 (tokenizer.apply_chat_template):
'<｜begin▁of▁sentence｜><｜User｜>What is 15% of 80?<｜Assistant｜>\n\nThe answer is **12**.<｜end▁of▁sentence｜><｜User｜>And 15% of 60?<｜Assistant｜><think>\n'
same string: True

the thinking of the first answer is in the prompt: False

  '<think>'                    -> token ids [151648]
  '</think>'                   -> token ids [151649]
  '<｜User｜>'                   -> token ids [151644]
  '<｜Assistant｜>'              -> token ids [151645]
  '<｜end▁of▁sentence｜>'        -> token ids [151643]
```

Three facts come out of this. First, `<think>` and `</think>` are single tokens (151648 and 151649), so they are the paper's "|special_token|". Second, the template itself writes `<think>\n` at the start of the model's turn. The model never has to decide whether to think; it is already inside the thinking part when it writes its first token. Third, an old answer in the chat history keeps only its summary. The template cuts everything up to `</think>`, so the next turn never sees old reasoning.

So the summary is the part meant for people, and also the part that stays in the conversation.

### Better than R1-Zero

> [!PAPER] · §2.3.1 · page 10
> [![The potential advantage: by carefully designing the pattern for cold-start data with human priors, we observe better performance against DeepSeek-R1-Zero; we believe the iterative training is a better way for reasoning models](/img/papers/deepseek-r1/p5-potential.png)](/img/papers/deepseek-r1/p5-potential.png)
>
> **What it says:** "By carefully designing the pattern for cold-start data with human priors, we observe better performance against DeepSeek-R1-Zero. We believe the iterative training is a better way for reasoning models."
>
> **What it means:**
>
> A "human prior" is what people already know about good answers: understand the question first, check the result, end with a clear summary. The cold-start data puts that knowledge into the model before RL starts. RL then improves a model that already writes in a good shape.
>
> "Iterative training" is the switching between SFT and RL. Note what v1 does not give here: a table of scores after each stage. It says "better performance" and moves on. The long version added that table, below.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · Table 3 · page 9
> [![Table 3 of the long version: benchmark results of R1-Zero, R1-Dev1, R1-Dev2, R1-Dev3 and R1 on English, code, maths and Chinese benchmarks; for example AIME 2024 is 77.9, 59.0, 74.0, 78.1 and 79.8, IF-Eval is 46.6, 71.7, 72.0, 78.1 and 83.3, and AlpacaEval 2.0 is 24.7, 50.1, 55.8, 62.1 and 87.6](/img/papers/deepseek-r1/p5-long-table3.png)](/img/papers/deepseek-r1/p5-long-table3.png)
>
> **What it says:** "Experimental results at each stage of DeepSeek-R1." AIME 2024 goes 77.9 (R1-Zero), 59.0 (Dev-1), 74.0 (Dev-2), 78.1 (Dev-3), 79.8 (R1). IF-Eval goes 46.6, 71.7, 72.0, 78.1, 83.3.
>
> **What it means:**
>
> Read the AIME row first, and remember the figure above: Dev-1 is not R1-Zero plus a cold start. Both start from DeepSeek-V3-Base, on two branches: thousands of RL steps for R1-Zero, only SFT on a few thousand cold-start examples for Dev-1. So Dev-1's 59.0 sits below R1-Zero's 77.9, but this is not a before-and-after measurement. It does not show that the cold start took away ability the model already had. It shows that a short SFT on a small set reaches less reasoning than long RL. The text of the long version describes Dev-1 the same way: "due to the limited size of the cold-start dataset, Dev1 exhibits a partial degradation in reasoning performance".
>
> Now read IF-Eval, a test of following format instructions. Dev-1 scores 71.7, against 46.6 for R1-Zero. So the cold-start branch starts out readable and obedient, but behind on reasoning. Stage 2 exists to add the reasoning: RL on top of Dev-1 gives Dev-2, which reaches 74.0 on AIME. The final R1 reaches 79.8.
>
> One caution. In v1, R1-Zero's AIME pass@1 is 71.0 (Table 2). In this long-version table it is 77.9. The two versions report different R1-Zero numbers; compare numbers only inside one version.

<figure class="fig sketch"><svg viewBox="0 0 600 410" role="img" aria-label="Bars for five models: R1-Zero, Dev1, Dev2, Dev3 and R1. AIME 2024: 77.9, 59.0, 74.0, 78.1, 79.8. IF-Eval: 46.6, 71.7, 72.0, 78.1, 83.3."><text class="sk-t sk-b" x="148" y="28" font-size="22" text-anchor="middle">AIME 2024</text><text class="sk-t sk-cq" x="148" y="54" font-size="19.5" text-anchor="middle">reasoning</text><path class="sk-l0" d="M6.3 290.9 C65.5 293.8, 120.1 293.6, 286.7 290.9 M7.5 291.9 C105.1 294.5, 204.2 294.5, 287.9 291.4"/><path class="sk-f0" d="M19 128.40999999999997L53 128.40999999999997Q58 128.40999999999997 58 133.40999999999997L58 287Q58 292 53 292L19 292Q14 292 14 287L14 133.40999999999997Q14 128.40999999999997 19 128.40999999999997Z"/><path class="sk-l0" d="M19.9 130.3 C25.2 127.4, 34.3 128.3, 52.6 129.7 M18.8 127.4 C32.2 127.7, 43.9 129.3, 53.4 127.3 M53 128.4 C58.1 126.5, 58 128.7, 58.9 131.9 M52.8 128.8 C55.1 129.6, 56.8 130.8, 59.1 134.8 M58.3 131.5 C57.5 170.5, 58.8 207.1, 56 289 M58.3 133.7 C58.4 167.8, 57.6 200.3, 57 286.9 M58 287 C58.7 288.4, 54.9 294.1, 51.8 291.7 M59.1 285.5 C59.3 290.6, 56 292.1, 52.9 294 M51.6 292.4 C40 291.7, 25.7 293.5, 21.2 293.7 M53.6 293 C44.2 292.7, 33.3 292.2, 19 291.9 M19 292 C17.8 291.9, 16 288.2, 15.5 285.1 M17.3 290.4 C16.6 293.3, 13.9 291.2, 12.6 285.8 M12.6 285.5 C13.2 242.7, 14 196.1, 14.8 135.2 M14.2 286.5 C13.5 243.6, 12.8 201.1, 13.9 132.7 M14 133.4 C15.1 127.9, 17.2 127.5, 17.6 128.3 M15.2 134.3 C15.4 128.2, 14.8 126.8, 19 127.9 M19 128.4 C19 128.4, 19 128.4, 19 128.4 M19 128.4 C19 128.4, 19 128.4, 19 128.4"/><text class="sk-t" x="36" y="120.40999999999997" font-size="19.5" text-anchor="middle">77.9</text><text class="sk-t" x="36" y="316" font-size="19.5" text-anchor="middle">Zero</text><path class="sk-f1" d="M75 168.1L109 168.1Q114 168.1 114 173.1L114 287Q114 292 109 292L75 292Q70 292 70 287L70 173.1Q70 168.1 75 168.1Z"/><path class="sk-l1" d="M74.7 168.8 C83 166.5, 87.5 168.7, 109.9 167.6 M75.2 168.5 C88.3 167.4, 102.5 168.4, 109.9 169 M109 168.1 C112.4 170.1, 114.3 171.8, 115.3 172.8 M108 168.2 C112.6 166, 116.1 171.5, 115.6 173.8 M114.6 171.8 C115.8 214.3, 113.4 257.8, 114.8 289 M113 173.6 C113.3 216, 112.8 259.2, 113.9 285.9 M114 287 C112.3 291.2, 110.5 291.8, 107.9 293.6 M115 287.8 C112.6 292.2, 114.2 291.2, 111.1 293.3 M110.5 293.3 C101.2 291.3, 94.5 292.3, 77.2 289.8 M109 293 C99.3 291.3, 88.6 292.1, 74.1 292.1 M75 292 C69.9 290, 72 291, 70.4 289 M74.4 290.4 C73 292.5, 70.8 291, 70.1 288.5 M71.9 286.7 C66.9 256.9, 68.9 230, 71.2 171 M70.9 287.2 C70.5 242.5, 70.9 198.2, 69.5 173.2 M70 173.1 C71.5 168.2, 69.9 167.9, 75.4 169.9 M71.7 173.3 C71.2 171.8, 74.1 169.2, 73.4 170.3 M75 168.1 C75 168.1, 75 168.1, 75 168.1 M75 168.1 C75 168.1, 75 168.1, 75 168.1"/><text class="sk-t sk-b" x="92" y="160.1" font-size="19.5" text-anchor="middle">59.0</text><text class="sk-t" x="92" y="316" font-size="19.5" text-anchor="middle">Dev1</text><path class="sk-f1" d="M131 136.6L165 136.6Q170 136.6 170 141.6L170 287Q170 292 165 292L131 292Q126 292 126 287L126 141.6Q126 136.6 131 136.6Z"/><path class="sk-l1" d="M129.4 136.2 C136.5 138.8, 145 137.8, 162.9 138.7 M131.6 136.2 C137.6 136, 145.4 136.3, 164.1 137.2 M165 136.6 C166.8 138.1, 170.6 139.4, 171.7 142.4 M163.1 136.5 C170 136.2, 170.4 136, 172 141.5 M170.9 140.8 C166.5 182.8, 169.2 229.4, 169.1 289 M170 142.2 C169.1 189.3, 171 237.2, 170.7 287.2 M170 287 C170.3 289.5, 170.4 294, 164 291 M170.9 285.7 C170.9 288.8, 167.3 290.2, 164.2 292.7 M164.9 294.1 C155.6 290.1, 149.6 290.2, 133.2 290.3 M164.3 293 C154.3 292.1, 141.7 292.1, 131.3 292.2 M131 292 C126.5 292.4, 127.9 289.3, 125.2 288.5 M131.6 290.5 C129.5 291.7, 127.8 290.8, 127.5 286.2 M126.9 287.8 C128.1 257, 126.8 222.5, 127.6 140 M125.4 287.8 C127.6 243.7, 126.8 199.7, 125 142.6 M126 141.6 C128 137.2, 126.9 137.1, 133.2 135.9 M128.1 141.1 C127.1 139.1, 128.5 135.3, 132.9 136.5 M131 136.6 C131 136.6, 131 136.6, 131 136.6 M131 136.6 C131 136.6, 131 136.6, 131 136.6"/><text class="sk-t" x="148" y="128.6" font-size="19.5" text-anchor="middle">74.0</text><text class="sk-t" x="148" y="316" font-size="19.5" text-anchor="middle">Dev2</text><path class="sk-f1" d="M187 127.99000000000001L221 127.99000000000001Q226 127.99000000000001 226 132.99L226 287Q226 292 221 292L187 292Q182 292 182 287L182 132.99Q182 127.99000000000001 187 127.99000000000001Z"/><path class="sk-l1" d="M188.6 126.5 C194.3 128.8, 202.6 129, 220.2 128.3 M188 129 C195.9 128.7, 204 128.4, 220.6 128.3 M221 128 C225.5 129, 226.8 129.8, 228 135 M222.7 127.7 C222.4 129.3, 224.6 128.4, 228.5 132.1 M227.2 132.8 C225.1 169.1, 224.1 204.6, 227.9 288.9 M227 133.8 C227.6 176.1, 227.4 219.3, 225.3 286.2 M226 287 C223.9 292.3, 226 291.8, 220.2 292.9 M226.7 288 C224.3 290.4, 225.5 294.4, 222.4 292 M219.4 290.6 C210 294.1, 204.7 293.3, 189.2 290.8 M221.9 293 C207.2 292.9, 194.8 292, 186.3 292.3 M187 292 C183 290.5, 183.9 292.1, 180 287.9 M188.7 290.6 C185.9 290.9, 179.7 290.6, 179.8 288.8 M181.9 289 C181.3 228.4, 181.3 170.7, 184 131.9 M182.2 286.2 C182.6 255.4, 182.7 222.1, 182.8 132.6 M182 133 C180 129.2, 183.9 129.2, 186.5 129.2 M180.1 131.8 C182.9 129.3, 182.8 129.3, 187.3 125.7 M187 128 C187 128, 187 128, 187 128 M187 128 C187 128, 187 128, 187 128"/><text class="sk-t" x="204" y="119.99000000000001" font-size="19.5" text-anchor="middle">78.1</text><text class="sk-t" x="204" y="316" font-size="19.5" text-anchor="middle">Dev3</text><path class="sk-f3" d="M243 124.41999999999999L277 124.41999999999999Q282 124.41999999999999 282 129.42L282 287Q282 292 277 292L243 292Q238 292 238 287L238 129.42Q238 124.41999999999999 243 124.41999999999999Z"/><path class="sk-l3 sk-hatch" d="M241 127.4 C241 127.4, 241 127.4, 241 127.4 M241 127.4 C241 127.4, 241 127.4, 241 127.4 M239.5 139.2 C242.5 135.5, 246.8 134.3, 255 127.6 M242.2 141.5 C245.5 136.1, 250.7 131.2, 252.5 126.5 M239.4 153.1 C246.9 146.7, 256.1 136.5, 267.3 126.2 M240.3 155.1 C248.7 145.1, 259.5 134.6, 266.1 126.8 M241.9 168.3 C252.5 157.4, 260.6 146.4, 275.6 125.8 M241.3 168.1 C248.9 159.6, 258.7 147.6, 276.1 126.6 M241.6 183.8 C250.6 171.6, 259 158.6, 278.4 138.4 M240.6 181.1 C250.7 173.2, 258.8 161.8, 278.4 137.9 M239.9 197.1 C254.8 181.8, 270.8 165.5, 278.3 152.2 M241.8 195.5 C252 185.3, 260.9 173.4, 278.2 153.4 M242.6 210.5 C251.5 199.9, 258.7 188.7, 277.1 166.3 M240.6 210.3 C250.3 197.9, 260.9 186.3, 279.3 165.9 M242.5 222.8 C250.4 214, 257.8 204.5, 277.4 180 M240.6 224.3 C252.1 209.2, 265.2 196.2, 279 178.5 M242.2 236.5 C253.3 225.4, 264.8 212.5, 278.3 192.7 M240.2 237.5 C253.2 222.9, 266.7 208.3, 278.9 192.7 M241.4 249.1 C255.1 237.4, 266.4 223.1, 278 205.1 M241.3 251.7 C252.5 236.5, 265.4 223, 280.2 206.8 M239 264.3 C255.2 246.6, 271.4 233.1, 278.4 219.1 M240 264.5 C250.3 254.8, 258.7 244.2, 279.5 220.1 M239.4 280.2 C257.7 263.9, 270.4 243.6, 279.4 235.6 M241.9 277.4 C252.6 263.9, 265.5 250.4, 279.5 235.3 M242.7 291.5 C255.3 275.7, 266.2 259.4, 280.3 247.2 M242.3 290 C250.5 281.4, 257.9 273.8, 280.2 247.6 M255.1 290.7 C265.5 281.6, 270.7 269.9, 280.8 260.4 M254.2 290.4 C265 278.5, 273.6 266.8, 278.4 260.4 M265.9 290.7 C273.1 284.7, 277.9 279.6, 279.3 275 M267 289.3 C270.4 286.2, 272.2 284, 279.2 276.5"/><path class="sk-l3" d="M242.1 125 C249.6 123.2, 257.4 125.8, 278.9 125.6 M242.5 123.8 C252.1 125.2, 260.9 123.7, 277.5 124.2 M277 124.4 C282.5 124.4, 283.4 124.2, 280.4 129.4 M277 123.6 C281.2 124.1, 282.2 126.9, 280.3 127 M283.8 130.4 C282 173.1, 282.5 217.7, 280.7 288.9 M282.8 128.4 C282.4 189.9, 282.6 250.4, 283 286.4 M282 287 C283.9 289.1, 281.1 291.8, 276.4 292.3 M282.5 288.2 C279.9 288.6, 280.8 292.5, 277.7 290.6 M276.7 292.4 C267.2 291.6, 254.5 293.5, 245.1 291.8 M276.7 292.9 C268.1 292.4, 260.9 291.9, 242.6 292.6 M243 292 C240.1 291, 239.8 288.8, 238 286.9 M242.6 290.7 C237.7 294.4, 237.5 290.2, 238.7 289.2 M235.9 287 C236.1 239.9, 238.5 191.5, 236.3 129.3 M237.4 287.5 C236.7 250, 236.7 214.1, 237.9 128.6 M238 129.4 C236.8 126.7, 237.5 122.7, 241.6 125 M237 131.2 C238.7 128.4, 240.4 126, 245.2 122.6 M243 124.4 C243 124.4, 243 124.4, 243 124.4 M243 124.4 C243 124.4, 243 124.4, 243 124.4"/><text class="sk-t sk-b" x="260" y="116.41999999999999" font-size="19.5" text-anchor="middle">79.8</text><text class="sk-t" x="260" y="316" font-size="19.5" text-anchor="middle">R1</text><text class="sk-t sk-b" x="452" y="28" font-size="22" text-anchor="middle">IF-Eval</text><text class="sk-t sk-cq" x="452" y="54" font-size="19.5" text-anchor="middle">following instructions</text><path class="sk-l0" d="M310.3 291.6 C369.3 291, 422.5 294, 591.1 291.6 M311.9 292.6 C395 295, 479.6 295.1, 592.7 291.6"/><path class="sk-f0" d="M323 194.14L357 194.14Q362 194.14 362 199.14L362 287Q362 292 357 292L323 292Q318 292 318 287L318 199.14Q318 194.14 323 194.14Z"/><path class="sk-l0" d="M323.9 192.4 C328.9 196.2, 336.2 192.4, 357.1 196.2 M323.3 194.1 C334.5 194.2, 344 193.6, 356.2 193.4 M357 194.1 C359.1 193.1, 363.9 196.3, 361.2 197.1 M355.3 192.9 C359 192.3, 363.8 193.6, 361.2 200.2 M360 201.3 C362.9 229.8, 360.4 258.6, 361.8 288.8 M362.6 198.5 C363 224.3, 363.5 249.4, 362.5 286.7 M362 287 C363.5 290.2, 360.2 291.7, 356.7 291.7 M362.2 288.4 C359.6 291.8, 360.1 290.6, 357.1 294.2 M358 294.1 C344 290, 332.8 290.1, 325.1 292.8 M357.7 292.9 C346.1 291.8, 335.1 291.8, 322.9 292.8 M323 292 C321.2 291.5, 319.8 289.9, 320.1 285.9 M325 290.9 C318.6 292.8, 319.4 289.8, 316.4 289.5 M318.3 285 C318.7 268.5, 319.1 246.4, 317.1 200 M318.8 286.5 C318.9 265, 318.7 242.4, 317.1 200.1 M318 199.1 C317.6 197.5, 319.6 193.8, 325.1 194.2 M317.8 199.5 C318.4 195.8, 322.1 195.9, 322 192.8 M323 194.1 C323 194.1, 323 194.1, 323 194.1 M323 194.1 C323 194.1, 323 194.1, 323 194.1"/><text class="sk-t" x="340" y="186.14" font-size="19.5" text-anchor="middle">46.6</text><text class="sk-t" x="340" y="316" font-size="19.5" text-anchor="middle">Zero</text><path class="sk-f1" d="M379 141.42999999999998L413 141.42999999999998Q418 141.42999999999998 418 146.42999999999998L418 287Q418 292 413 292L379 292Q374 292 374 287L374 146.42999999999998Q374 141.42999999999998 379 141.42999999999998Z"/><path class="sk-l1" d="M378.7 143 C386.8 142, 393.7 139.5, 414.4 141.7 M379.7 140.6 C390.6 141.5, 402.7 142.5, 412.7 140.4 M413 141.4 C417.8 139.9, 415.8 142.6, 417.6 145.6 M414.9 139.9 C416.4 141.3, 418.1 141.9, 417.7 146.7 M416.3 144.8 C417.2 184.2, 419.8 223, 416.2 288.8 M417.4 145.9 C415.7 180.1, 416.4 213.6, 417.1 287.9 M418 287 C417.1 288.6, 415.7 293.9, 412.8 293.5 M418.1 286.3 C418 288.4, 418.2 289.7, 415.3 293.5 M412.4 290.6 C398.4 294.1, 387.9 293.3, 381.1 293.3 M413.1 292.9 C401.2 292.7, 388.2 291.7, 377.9 293 M379 292 C377.7 294, 375.8 288.3, 374.9 285.4 M377.7 290.9 C375 292.1, 376.3 289.6, 373.8 287.2 M373.3 286.2 C372.3 232, 373.9 178.9, 373.4 147.8 M373.3 287.2 C373.8 236.7, 374.6 185, 374.9 146 M374 146.4 C374 141, 376.6 141.8, 378.5 143.4 M374.3 146 C374.2 141.9, 376.4 140.8, 381.5 142.9 M379 141.4 C379 141.4, 379 141.4, 379 141.4 M379 141.4 C379 141.4, 379 141.4, 379 141.4"/><text class="sk-t sk-b" x="396" y="133.42999999999998" font-size="19.5" text-anchor="middle">71.7</text><text class="sk-t" x="396" y="316" font-size="19.5" text-anchor="middle">Dev1</text><path class="sk-f1" d="M435 140.79999999999998L469 140.79999999999998Q474 140.79999999999998 474 145.79999999999998L474 287Q474 292 469 292L435 292Q430 292 430 287L430 145.79999999999998Q430 140.79999999999998 435 140.79999999999998Z"/><path class="sk-l1" d="M433.4 141.2 C440.2 140.8, 446.9 139.5, 467.4 139.3 M436.1 141.3 C446.8 140.9, 459.1 141.3, 469.1 141.7 M469 140.8 C472.1 138.7, 472.1 141, 473.9 146.1 M470 139.1 C473.9 142.4, 472.4 142.4, 474.1 145.3 M472.6 144.7 C475.8 176.9, 474.7 203.3, 475 288.8 M474.4 145.5 C474.1 201.1, 475 258.3, 474 286.9 M474 287 C475.1 291.4, 471.3 291.7, 468.9 291 M473.9 288.6 C476.4 290, 471.3 293.8, 468.4 292.9 M466.9 291.4 C464 292.8, 456.6 291.1, 437.1 293.8 M468.4 292.9 C456.2 291.3, 443.6 291.6, 435.2 293.1 M435 292 C429.9 292, 431.7 291, 429.7 284.9 M434.9 291 C431.4 291.3, 428.2 289.4, 431.2 284.8 M428.3 287.3 C430 239.7, 428.4 186.7, 429.8 147.7 M430 287.8 C430.8 249.5, 430.4 209.8, 430.4 146.3 M430 145.8 C430.5 140.9, 433.6 141.9, 436.3 140.2 M430.7 144.7 C430.1 140.1, 430.7 142.8, 435.9 140 M435 140.8 C435 140.8, 435 140.8, 435 140.8 M435 140.8 C435 140.8, 435 140.8, 435 140.8"/><text class="sk-t" x="452" y="132.79999999999998" font-size="19.5" text-anchor="middle">72.0</text><text class="sk-t" x="452" y="316" font-size="19.5" text-anchor="middle">Dev2</text><path class="sk-f1" d="M491 127.99000000000001L525 127.99000000000001Q530 127.99000000000001 530 132.99L530 287Q530 292 525 292L491 292Q486 292 486 287L486 132.99Q486 127.99000000000001 491 127.99000000000001Z"/><path class="sk-l1" d="M492.6 127.3 C498.1 126.5, 504.5 126.4, 524.7 129.2 M490.3 127.7 C505.1 127.3, 517.7 127, 525.6 128.6 M525 128 C526.4 129.8, 528.4 131.6, 530.3 134.5 M525.2 126 C526.2 126.2, 531.7 130.6, 530.6 131.8 M528.9 132.5 C530.1 185.4, 529.8 236, 529.3 288.8 M529.2 132.8 C528.5 186, 527.4 240.8, 530.8 286 M530 287 C528.7 289.8, 526.9 293.9, 525 292.9 M529.8 286.5 C529.7 291.6, 529.5 292.9, 526.6 292.2 M525.7 292.3 C518.4 292.4, 511.7 294.3, 493.1 289.9 M526 292.9 C518.1 292.1, 510.3 291.6, 490.2 291 M491 292 C486.4 290.1, 487.7 289.4, 484.5 288.7 M492 291.1 C487.8 290.5, 485.2 289.2, 483.6 287.5 M487.7 288.5 C483.1 239.3, 482.7 191.4, 486.2 131 M486.7 286.2 C484 229.5, 484.6 168.9, 486 132.1 M486 133 C486.9 128.7, 486.2 129.8, 489.6 129.3 M487.1 131.2 C485.9 131.1, 490.1 127.6, 490.3 129.9 M491 128 C491 128, 491 128, 491 128 M491 128 C491 128, 491 128, 491 128"/><text class="sk-t" x="508" y="119.99000000000001" font-size="19.5" text-anchor="middle">78.1</text><text class="sk-t" x="508" y="316" font-size="19.5" text-anchor="middle">Dev3</text><path class="sk-f3" d="M547 117.07L581 117.07Q586 117.07 586 122.07L586 287Q586 292 581 292L547 292Q542 292 542 287L542 122.07Q542 117.07 547 117.07Z"/><path class="sk-l3 sk-hatch" d="M545 120 C545 120, 545 120, 545 120 M545 120 C545 120, 545 120, 545 120 M543.9 135.4 C551.2 129.4, 551.9 124.2, 558.3 118.3 M544.5 133.3 C549 129.9, 550.8 127.3, 556.6 120.5 M546.4 149.5 C549.7 139.8, 558.3 132.5, 569.8 121.7 M544.6 147.3 C550.2 139.5, 556.8 132.1, 569 120.5 M546.2 162.5 C558.8 144.1, 572.6 127.7, 580.4 119 M545.5 160.3 C557.8 147.3, 569.3 135.2, 581.2 120 M543.8 173 C559.9 162.8, 568.5 147.1, 589.1 124.5 M544.5 173.8 C555.4 165.9, 563.5 154.3, 588.5 124.2 M546.8 190.5 C556 176.4, 564.8 165.2, 588.4 139.7 M545.1 189.2 C561.7 170.2, 578.2 150.4, 589.4 138.9 M544.8 200.5 C562.5 182.8, 575.3 163.6, 587.9 153.7 M545.7 202.5 C559.5 186.6, 571.9 171.8, 588.9 152.9 M544.8 218 C556.6 205.9, 565.1 194.3, 587.5 166.5 M545.1 217.1 C559.9 198.5, 577.6 178.7, 587.6 164.9 M545.3 230.6 C557.6 215.4, 572.7 199.2, 590 180.5 M545 230.5 C555.8 216.3, 567.7 201.7, 588.1 180.1 M545.8 243.9 C555.5 232.7, 564.7 223.8, 587.8 192.2 M544.9 242.3 C558.4 226, 573.4 209.4, 589.2 192.5 M543.3 258.5 C555.8 243.2, 572.4 225.6, 590.6 206.2 M545.7 258.3 C561.2 240.1, 576 221.8, 589.2 206.6 M544.2 272.9 C561.7 252.4, 576 235.2, 586.5 221.9 M544.2 270.6 C558.4 255.1, 572.2 239, 587.5 220.9 M546.5 285.2 C563.7 264, 576.2 244.9, 589.2 235.4 M544.6 284.6 C560.9 267, 578 248.4, 588 235.3 M551.3 294.5 C559.7 281.7, 574 266.4, 588.9 246.5 M550.4 293.3 C557.8 284, 566.6 274.3, 588.3 248.5 M562.2 295.2 C571.7 280.5, 581 267.7, 586.3 260.5 M562.4 294.1 C569.4 284.5, 577.6 274.1, 589.1 263 M574.3 294.7 C575.5 288, 578.5 285.1, 589.5 275 M574.2 293.3 C578.6 288.9, 581.2 283.8, 588 275.3"/><path class="sk-l3" d="M546.1 118.5 C553.4 118.9, 559.3 116.8, 578.9 119.1 M547 117.4 C554.5 116.4, 563.2 117.1, 580.3 117.1 M581 117.1 C583.4 117.9, 584.9 118.7, 587.1 121.6 M579.5 119.1 C585.1 118.8, 584.2 116.7, 587.5 124.4 M585.6 122.8 C582.9 185.4, 584 252.8, 586.5 288.7 M585 122.3 C587.5 163.1, 588.9 205.7, 586.3 286.2 M586 287 C584.3 290.9, 586.4 293.9, 581.3 292.3 M585.5 286.6 C585.4 289.8, 584.8 291, 581.9 290.8 M583 294.1 C571.2 290.8, 561.5 290.9, 549.1 290.9 M580.8 292.8 C572.2 291.6, 560.5 291.5, 546.5 291.3 M547 292 C543.5 290.6, 543.7 290.5, 542.6 287.7 M545.9 291.2 C544.7 294, 543 288.8, 542.4 287.8 M541.7 286.5 C542.1 249.3, 544 209.1, 543 121.1 M542 287.5 C542.2 220.6, 540.4 156, 541.1 122.9 M542 122.1 C543.7 118.9, 544.3 115.9, 549.1 117.8 M544 123.2 C541.7 117.8, 542.7 117, 548.2 119.5 M547 117.1 C547 117.1, 547 117.1, 547 117.1 M547 117.1 C547 117.1, 547 117.1, 547 117.1"/><text class="sk-t sk-b" x="564" y="109.07" font-size="19.5" text-anchor="middle">83.3</text><text class="sk-t" x="564" y="316" font-size="19.5" text-anchor="middle">R1</text><text class="sk-t" x="300" y="356" font-size="20" text-anchor="middle">Dev1 follows instructions, but reasons less.</text><text class="sk-t sk-b" x="300" y="386" font-size="20" text-anchor="middle">The later stages win the reasoning back.</text></svg><figcaption>In short: two rows of the long version's Table 3, drawn to scale. On AIME 2024 the five models score 77.9 (R1-Zero), 59.0 (Dev-1), 74.0 (Dev-2), 78.1 (Dev-3) and 79.8 (R1). On IF-Eval they score 46.6, 71.7, 72.0, 78.1 and 83.3. Dev-1 follows instructions better than R1-Zero but reasons less, and the later stages win the reasoning back.</figcaption></figure>

## Stage 2: Reasoning-oriented RL {§2.3.2}

<figure class="fig"><svg viewBox="0 0 840 300" role="img" aria-label="The four stages of DeepSeek-R1: cold-start SFT, reasoning RL, rejection sampling with SFT on 800k samples, and RL for all scenarios; stage 2 is highlighted."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="43.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="105.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="105.0" y1="48.0" x2="105.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-ghost" x="463.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="525.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="525.0" y1="48.0" x2="525.0" y2="88.0" marker-end="url(#ah)"/><text class="t-muted" x="595.0" y="72.0" text-anchor="start">a fresh start</text><rect class="box" x="15.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="27.0" y="116.0" text-anchor="start">1  Cold start</text><text class="t-note" x="27.0" y="140.0" text-anchor="start">SFT of V3-Base on</text><text class="t-note" x="27.0" y="158.0" text-anchor="start">thousands of long</text><text class="t-note" x="27.0" y="176.0" text-anchor="start">readable CoT examples</text><line class="grid" x1="25.0" y1="190.0" x2="185.0" y2="190.0"/><text class="t-tick" x="27.0" y="212.0" text-anchor="start">no reward (SFT)</text><line class="edge" x1="197.0" y1="158.0" x2="222.0" y2="158.0" marker-end="url(#ah)"/><rect class="box-on" x="225.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-on" x="237.0" y="116.0" text-anchor="start">2  Reasoning RL</text><text class="t-note" x="237.0" y="140.0" text-anchor="start">GRPO, as for R1-Zero</text><text class="t-note" x="237.0" y="158.0" text-anchor="start">maths, code, science,</text><text class="t-note" x="237.0" y="176.0" text-anchor="start">logic prompts</text><line class="grid" x1="235.0" y1="190.0" x2="395.0" y2="190.0"/><text class="t-tick" x="237.0" y="212.0" text-anchor="start">rules + language</text><line class="edge-dim" x1="407.0" y1="158.0" x2="432.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="435.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="447.0" y="116.0" text-anchor="start">3  Rejection sampling</text><text class="t-note" x="447.0" y="140.0" text-anchor="start">600k reasoning +</text><text class="t-note" x="447.0" y="158.0" text-anchor="start">200k non-reasoning</text><text class="t-note" x="447.0" y="176.0" text-anchor="start">= 800k; SFT of V3-Base</text><line class="grid" x1="445.0" y1="190.0" x2="605.0" y2="190.0"/><text class="t-tick" x="447.0" y="212.0" text-anchor="start">filters, 2 epochs</text><line class="edge" x1="617.0" y1="158.0" x2="642.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="645.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="657.0" y="116.0" text-anchor="start">4  RL, all scenarios</text><text class="t-note" x="657.0" y="140.0" text-anchor="start">reasoning: rules</text><text class="t-note" x="657.0" y="158.0" text-anchor="start">general: reward</text><text class="t-note" x="657.0" y="176.0" text-anchor="start">models</text><line class="grid" x1="655.0" y1="190.0" x2="815.0" y2="190.0"/><text class="t-tick" x="657.0" y="212.0" text-anchor="start">helpful + harmless</text><text class="t-muted" x="420.0" y="246.0" text-anchor="middle">its answers, not its weights</text><line class="edge" x1="735.0" y1="226.0" x2="735.0" y2="258.0" marker-end="url(#ah)"/><rect class="box-1" x="680.0" y="260.0" width="110.0" height="32.0" rx="8"/><text class="t-s1" x="735.0" y="281.0" text-anchor="middle">DeepSeek-R1</text><text class="t-on" x="315.0" y="84.0" text-anchor="middle">you are here</text></svg><figcaption>Stage 2 runs the R1-Zero recipe on the cold-started model, with one new reward for language consistency.</figcaption></figure>

> [!PAPER] · §2.3.2 · page 10
> [![Section 2.3.2: after fine-tuning DeepSeek-V3-Base on the cold start data, we apply the same large-scale reinforcement learning training process as employed in DeepSeek-R1-Zero, focused on coding, mathematics, science, and logic reasoning, which involve well-defined problems with clear solutions](/img/papers/deepseek-r1/p5-rl-reasoning.png)](/img/papers/deepseek-r1/p5-rl-reasoning.png)
>
> **What it says:** "we apply the same large-scale reinforcement learning training process as employed in DeepSeek-R1-Zero." The focus is "coding, mathematics, science, and logic reasoning, which involve well-defined problems with clear solutions."
>
> **What it means:**
>
> Nothing new in the algorithm: GRPO from [Part 2](part-2-grpo.md), with the rule-based rewards from [Part 3](part-3-rewards-and-the-template.md). Only the starting point changed. Instead of the raw base model, RL starts from Dev-1, which already writes readable chains of thought.
>
> "Well-defined problems with clear solutions" is the condition for rule-based rewards. A maths problem has one right number; a program passes its tests or fails. A program can check the answer, so no neural judge is needed and there is nothing for the model to trick. An essay has no such check, so essays wait until stage 4.

### The language consistency reward

> [!PAPER] · §2.3.2 · page 10
> [![The language problem: CoT often exhibits language mixing, particularly when RL prompts involve multiple languages; to mitigate it, a language consistency reward is introduced, calculated as the proportion of target language words in the CoT](/img/papers/deepseek-r1/p5-lang-reward.png)](/img/papers/deepseek-r1/p5-lang-reward.png)
>
> **What it says:** "CoT often exhibits language mixing, particularly when RL prompts involve multiple languages." The fix is "a language consistency reward during RL training, which is calculated as the proportion of target language words in the CoT."
>
> **What it means:**
>
> Why would a model mix languages at all? DeepSeek-V3-Base read a great deal of English and Chinese. The accuracy reward checks only the final answer. It does not care which language the thinking uses. If a Chinese phrase helps the model reach the right number, RL rewards it. Over thousands of steps the thinking drifts toward whatever mix works, and the mix is unreadable for most people.
>
> The fix is to pay for consistency directly. The "target language" is the language of the question. The reward is the share of the thinking's words that are in that language. A thinking part all in English, for an English question, gets 1. Half English and half Chinese gets 0.5.

The v1 text gives this reward in words. The long version writes it as Equation 7:

$$
R_{\text{language}} = \frac{\text{Num}(\text{Words}_{\text{target}})}{\text{Num}(\text{Words})}
$$

Read it left to right. $$R_{\text{language}}$$ is the language reward, a number from 0 to 1. The top, $$\text{Num}(\text{Words}_{\text{target}})$$, counts the words of the chain of thought that are in the target language. The bottom, $$\text{Num}(\text{Words})$$, counts all its words. Only the thinking part is counted, not the summary.

The paper does not say how it counts words. English has spaces between words; Chinese has none. We made one choice and wrote it down: a run of Latin letters is one English word, and each Chinese character is one word. Digits, symbols and punctuation are not words. Here is a tiny example: an English question, "What is 15% of 80?", and a thinking part that drifts into Chinese.

<figure class="fig"><svg viewBox="0 0 840 166" role="img" aria-label="The thinking of case B split into words: English words in one colour, Chinese characters in another; 6 of 11 words are English."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="15.0" y="22.0" text-anchor="start">English question: "What is 15% of 80?"  The thinking, split into words:</text><rect class="box-1" x="15.0" y="40.0" width="71.0" height="30.0" rx="6"/><text class="t-tick" x="50.5" y="60.0" text-anchor="middle">First</text><rect class="box-1" x="94.0" y="40.0" width="38.0" height="30.0" rx="6"/><text class="t-tick" x="113.0" y="60.0" text-anchor="middle">of</text><rect class="box-1" x="140.0" y="40.0" width="38.0" height="30.0" rx="6"/><text class="t-tick" x="159.0" y="60.0" text-anchor="middle">is</text><rect class="box-2" x="186.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="203.0" y="60.0" text-anchor="middle">然</text><rect class="box-2" x="228.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="245.0" y="60.0" text-anchor="middle">后</text><rect class="box-2" x="270.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="287.0" y="60.0" text-anchor="middle">是</text><rect class="box-2" x="312.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="329.0" y="60.0" text-anchor="middle">所</text><rect class="box-2" x="354.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="371.0" y="60.0" text-anchor="middle">以</text><rect class="box-1" x="396.0" y="40.0" width="49.0" height="30.0" rx="6"/><text class="t-tick" x="420.5" y="60.0" text-anchor="middle">Let</text><rect class="box-1" x="453.0" y="40.0" width="38.0" height="30.0" rx="6"/><text class="t-tick" x="472.0" y="60.0" text-anchor="middle">me</text><rect class="box-1" x="499.0" y="40.0" width="71.0" height="30.0" rx="6"/><text class="t-tick" x="534.5" y="60.0" text-anchor="middle">check</text><rect class="box-1" x="15.0" y="86.0" width="14.0" height="14.0" rx="3"/><text class="t-note" x="36.0" y="98.0" text-anchor="start">English (the target): 6 words</text><rect class="box-2" x="300.0" y="86.0" width="14.0" height="14.0" rx="3"/><text class="t-note" x="321.0" y="98.0" text-anchor="start">Chinese: 5 words (one per character)</text><text class="t-on" x="15.0" y="130.0" text-anchor="start">Reward_language = 6 / 11 = 0.545</text><text class="t-muted" x="15.0" y="152.0" text-anchor="start">Digits, %, +, = and . are not words, so they do not count either way.</text></svg><figcaption>Our word count on a thinking part that drifts into Chinese. Six of the eleven words are English, so the language reward is 6 / 11 = 0.545.</figcaption></figure>

**Method 1: our own word splitter.** Python's `unicodedata` module knows the official Unicode name of every character. A Latin letter's name starts with "LATIN"; a Chinese character's name starts with "CJK UNIFIED IDEOGRAPH".

```python
def script_of(ch):
    """'en' for a Latin letter, 'zh' for a CJK ideograph, None for digits, spaces, symbols and punctuation."""
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, '')
    if name.startswith('LATIN'):
        return 'en'
    if name.startswith('CJK UNIFIED IDEOGRAPH') or name.startswith('CJK COMPATIBILITY IDEOGRAPH'):
        return 'zh'
    return 'other'                                   # Greek, Cyrillic, ... count as words of another language


def words_scratch(text):
    """Split text into (word, language) pairs. A run of Latin letters is one English word.
    Chinese is written without spaces, so each Han character counts as one word."""
    out, cur, cur_lang = [], '', None
    for ch in text:
        s = script_of(ch)
        if s in ('en', 'other'):                     # letters that build a word
            if cur and cur_lang != s:                 # a change of script ends the current word
                out.append((cur, cur_lang)); cur = ''
            cur, cur_lang = cur + ch, s
            continue
        if cur:                                       # a space, digit, symbol or Han character ends it
            out.append((cur, cur_lang)); cur = ''
        if s == 'zh':
            out.append((ch, 'zh'))                    # one Han character = one word
    if cur:
        out.append((cur, cur_lang))
    return out


def lang_reward_scratch(cot, target):
    """Reward_language = Num(Words_target) / Num(Words). A text with no words at all gets 0."""
    ws = words_scratch(cot)
    if not ws:
        return 0.0, 0, 0
    n_target = sum(1 for _, lang in ws if lang == target)
    return n_target / len(ws), n_target, len(ws)
```

**Method 2: the `regex` library.** It understands Unicode script classes: `\p{Han}` matches a Chinese character and `\p{Latin}` a Latin letter. One pattern finds all the words at once.

```python
WORD = regex.compile(r'\p{Han}|\p{Latin}+|[^\P{L}\p{Latin}\p{Han}]+')   # one Han char, a Latin run, or a run of other letters


def lang_reward_regex(cot, target):
    ws = WORD.findall(cot)
    if not ws:
        return 0.0, 0, 0
    pat = {'en': r'\p{Latin}+', 'zh': r'\p{Han}'}[target]
    n_target = sum(1 for w in ws if regex.fullmatch(pat, w))
    return n_target / len(ws), n_target, len(ws)
```

We ran both on four thinking parts: English for English, English drifting into Chinese, Chinese with two English words, and English for a Chinese question. The output (`results/r1_part5_lang_stdout.txt`):

```text
tiny example: how Method 1 splits case B
  words: First/en of/en is/en 然/zh 后/zh 是/zh 所/zh 以/zh Let/en me/en check/en

A: English question, English thinking
  target=en  method 1: 13/13 = 1.000   method 2: 13/13 = 1.000   agree: True
B: English question, thinking drifts into Chinese
  target=en  method 1: 6/11 = 0.545   method 2: 6/11 = 0.545   agree: True
C: Chinese question, Chinese thinking with two English terms
  target=zh  method 1: 12/14 = 0.857   method 2: 12/14 = 0.857   agree: True
D: Chinese question, thinking all in English
  target=zh  method 1: 0/9 = 0.000   method 2: 0/9 = 0.000   agree: True

both methods agree on all 4 strings: True
```

![The terminal output of r1_part5_lang.py: both methods agree on all four strings, and the summed rewards and advantages of a group of four answers](/img/papers/deepseek-r1/p5-lang-run.png)

Case D is the interesting one. The thinking is perfect English and fully correct, but the question was in Chinese, so the reward is 0. The reward is not "prefer English". It is "answer in the language you were asked in". The paper's later limitations section notes that R1 is tuned for Chinese and English only. A question in a third language can still get English thinking.

<figure class="fig sketch"><svg viewBox="0 0 600 320" role="img" aria-label="A number line of the language reward from 0 to 1. Chinese question with English thinking: 0.000. English question that drifts into Chinese: 0.545. Chinese thinking with two English terms: 0.857. English question with English thinking: 1.000."><text class="sk-t sk-b" x="300" y="28" font-size="22" text-anchor="middle">language reward, from 0 to 1</text><path class="sk-l0 sk-thick" d="M59 129.4 C156.9 131.7, 252.1 131.5, 539.3 129.4 M59.7 129.9 C227.3 132.5, 395.8 132.5, 540 129.7"/><circle class="sk-fbad" cx="60" cy="130" r="10"/><path class="sk-lbad" d="M65.1 121 C66.9 122, 67.7 124.8, 68.5 126.6 C69.3 128.5, 70.3 130.1, 69.8 132.1 C69.3 134, 67.6 136.9, 65.7 138.3 C63.7 139.8, 60.1 141, 57.9 140.7 C55.7 140.4, 53.6 138.2, 52.6 136.6 C51.5 135, 51.8 133, 51.6 130.9 C51.4 128.9, 50.5 126, 51.4 124.3 C52.3 122.6, 54.8 121.3, 57.1 121 C59.5 120.7, 63.8 121.9, 65.5 122.5 C67.2 123.2, 67.2 124.5, 67.3 124.7 M62.1 120.7 C63.9 121.3, 65.5 123.7, 67 125.6 C68.4 127.4, 71.3 129.8, 70.9 131.6 C70.6 133.3, 66.6 134.9, 64.9 136.3 C63.2 137.6, 62.5 139.8, 60.8 139.9 C59.1 139.9, 56.1 138.1, 54.6 136.6 C53.2 135.1, 52.7 133, 52.3 130.9 C51.8 128.7, 51.1 125.5, 51.9 123.8 C52.6 122.2, 54.9 121.5, 56.8 121 C58.6 120.5, 62.1 121.2, 63 120.9 C63.8 120.5, 62.1 118.9, 61.8 119"/><circle class="sk-f2" cx="321.6" cy="130" r="10"/><path class="sk-l2" d="M322.8 120.1 C324.7 120.5, 327.8 121.6, 329.4 123.2 C330.9 124.9, 332.2 127.8, 332.1 130.1 C331.9 132.3, 330.1 135.2, 328.6 136.9 C327.2 138.6, 325.7 139.6, 323.6 140.1 C321.5 140.6, 317.8 140.7, 316 139.7 C314.3 138.7, 313.3 136.4, 312.9 134.3 C312.5 132.1, 313 129.2, 313.6 127 C314.3 124.8, 314.8 122.2, 316.8 121.1 C318.8 120, 324 120.5, 325.6 120.4 C327.3 120.3, 327 120.2, 326.8 120.5 M324.3 120.9 C326.4 121.6, 328.6 122.9, 329.8 124.5 C330.9 126, 331.6 128, 331.3 130.1 C331.1 132.1, 329.4 135.3, 328 136.8 C326.6 138.2, 324.7 138.2, 323 138.7 C321.3 139.2, 319.3 140.3, 317.8 139.7 C316.4 139, 315.5 137, 314.3 135.1 C313.2 133.1, 310.9 130, 311 127.9 C311.2 125.7, 313 123.2, 315.2 122 C317.3 120.7, 322.7 120.3, 324.1 120.2 C325.4 120.2, 323.5 121.6, 323.2 121.4"/><circle class="sk-f1" cx="471.36" cy="130" r="10"/><path class="sk-l1" d="M470.6 120 C472.5 119.7, 474.1 121.2, 475.6 122.5 C477.1 123.8, 478.9 125.9, 479.5 128 C480.1 130, 480 133.1, 479.2 134.8 C478.5 136.6, 476.9 137.8, 475.1 138.7 C473.2 139.5, 470.1 140.5, 468.1 139.9 C466.1 139.3, 464 136.8, 463.1 135.2 C462.1 133.5, 462.2 132.2, 462.5 130 C462.8 127.8, 463.5 123.6, 465 122 C466.6 120.3, 470.5 120.4, 471.7 119.9 C472.9 119.4, 472.2 118.6, 472.1 118.9 M471.4 118.1 C473.1 117.7, 475.8 118.5, 477.2 120.2 C478.6 122, 479.3 126.3, 479.7 128.6 C480 130.8, 480.2 131.8, 479.1 133.8 C478 135.7, 474.9 139.6, 473.3 140.5 C471.7 141.4, 470.7 140, 469.3 139.2 C467.9 138.4, 466 137.6, 464.8 135.9 C463.5 134.1, 461.8 130.8, 461.9 128.7 C462 126.6, 463.8 124.6, 465.2 123.2 C466.5 121.7, 468.7 120.3, 470 119.9 C471.3 119.5, 472.4 120.6, 472.7 120.8"/><circle class="sk-f3" cx="540" cy="130" r="10"/><path class="sk-l3" d="M537.5 120.8 C539.1 119.9, 540.9 119.7, 542.5 120.2 C544.2 120.7, 546 121.8, 547.3 123.9 C548.6 125.9, 550.2 129.9, 550.2 132.4 C550.2 134.9, 548.8 137.2, 547.3 138.7 C545.9 140.2, 543.4 141.7, 541.4 141.5 C539.3 141.4, 536.7 139.2, 534.9 137.8 C533.2 136.5, 531.4 135.2, 531.1 133.2 C530.7 131.2, 531.3 127.8, 532.7 125.6 C534.1 123.4, 538 120.8, 539.6 120 C541.1 119.2, 541.8 120.5, 541.7 120.7 M537.3 118.9 C539.2 118, 541.3 118.1, 543.4 119.5 C545.5 120.9, 549 124.7, 549.9 127.1 C550.8 129.5, 549.5 131.9, 548.8 133.9 C548.1 135.8, 547.2 137.4, 545.7 138.8 C544.2 140.1, 541.6 142.2, 539.7 141.8 C537.8 141.4, 535.6 138.6, 534.3 136.5 C533 134.5, 531.9 131.6, 531.9 129.7 C531.9 127.7, 533.2 126.3, 534.2 124.6 C535.2 123, 537.5 120.6, 538.1 119.9 C538.7 119.2, 538 120.6, 537.9 120.5"/><text class="sk-t sk-cq" x="321.6" y="76" font-size="19.5" text-anchor="middle">drifts into Chinese</text><text class="sk-t sk-b" x="321.6" y="106" font-size="21" text-anchor="middle">0.545</text><text class="sk-t sk-cq" x="592" y="76" font-size="19.5" text-anchor="end">all English</text><text class="sk-t sk-c3 sk-b" x="592" y="106" font-size="21" text-anchor="end">1.000</text><text class="sk-t sk-cbad sk-b" x="10" y="168" font-size="21" text-anchor="start">0.000</text><text class="sk-t sk-cq" x="10" y="196" font-size="19.5" text-anchor="start">Chinese question,</text><text class="sk-t sk-cq" x="10" y="222" font-size="19.5" text-anchor="start">English thinking</text><text class="sk-t sk-b" x="471.36" y="168" font-size="21" text-anchor="middle">0.857</text><text class="sk-t sk-cq" x="471.36" y="196" font-size="19.5" text-anchor="middle">Chinese, two</text><text class="sk-t sk-cq" x="471.36" y="222" font-size="19.5" text-anchor="middle">English terms</text><text class="sk-t" x="300" y="270" font-size="20" text-anchor="middle">The reward is not "prefer English".</text><text class="sk-t sk-b" x="300" y="300" font-size="20" text-anchor="middle">It is "use the language of the question".</text></svg><figcaption>In short: the four cases on a line from 0 to 1. English thinking for a Chinese question gets 0.000, the drift into Chinese 0.545, Chinese with two English terms 0.857, and English for an English question 1.000. The reward pays for the language of the question, not for English.</figcaption></figure>

### Summing the two rewards

> [!PAPER] · §2.3.2 · page 10
> [![The cost of the language reward: ablation experiments show a slight degradation in the model's performance, but this reward aligns with human preferences and makes the output more readable; the accuracy reward and the language consistency reward are directly summed to form the final reward, and RL runs until convergence on reasoning tasks](/img/papers/deepseek-r1/p5-lang-cost.png)](/img/papers/deepseek-r1/p5-lang-cost.png)
>
> **What it says:** "ablation experiments show that such alignment results in a slight degradation in the model's performance, this reward aligns with human preferences, making it more readable." The two rewards are combined "by directly summing them to form the final reward", and RL runs "until it achieves convergence on reasoning tasks."
>
> **What it means:**
>
> This is an honest trade. Mixing languages helped the model a little, maybe because some ideas are shorter or more common in one language. Forcing one language takes that help away, and scores drop a little. The authors pay this price for readability.
>
> "Directly summing" is the simplest way to join two rewards. An answer's reward becomes accuracy (0 or 1) plus language (0 to 1). No weights, no tuning. The paper does not say whether the format reward of R1-Zero is still added; the phrase "the same large-scale reinforcement learning training process" suggests it is.

Here is the sum as an equation, as v1 describes it:

$$
r_i = r_i^{\text{acc}} + R_{\text{language}}(o_i)
$$

Here $$r_i$$ is the reward of answer $$o_i$$, the $$i$$-th answer in a group. The accuracy part $$r_i^{\text{acc}}$$ is 1 if its final answer is right and 0 if not. The last term is the language reward of its thinking. So the reward now ranges from 0 to 2.

Why does a small extra number change anything? Because GRPO compares answers inside a group. We took four answers to "What is 15% of 80?": right in English, right but mixed, wrong in English, wrong and mixed. Then we computed the GRPO advantage of Part 2 twice: with the summed reward and with accuracy alone.

```text
final reward of §2.3.2 for a group of 4 answers to the English question (accuracy 1 or 0, plus language)
  right, English  accuracy=1  language=1.000  reward=2.000  advantage=+1.097
  right, mixed    accuracy=1  language=0.545  reward=1.545  advantage=+0.449
  wrong, English  accuracy=0  language=1.000  reward=1.000  advantage=-0.328
  wrong, mixed    accuracy=0  language=0.375  reward=0.375  advantage=-1.219
  accuracy alone gives advantages +0.866, +0.866, -0.866, -0.866 : the two right answers look the same
  (advantages from group_advantages() of r1_part2_grpo.py: std over G - 1, eps 1e-4)
```

The fourth answer mixes more than case B: only 0.375 of its thinking words are English. Check the first advantage by hand. The four rewards are 2, 1.545, 1 and 0.375, with mean 1.230 and standard deviation 0.702. So the first advantage is $$(2 - 1.230)/0.702 = +1.097$$.

The advantages come from the same `group_advantages()` function as in [Part 2](part-2-grpo.md), so the standard deviation divides by $$G - 1$$. That is why accuracy alone gives $$\pm 0.866$$ here and not $$\pm 1$$.

With accuracy alone, the clean answer and the mixed answer get the same push, +0.866. With the sum, the clean one gets +1.097 and the mixed one only +0.449. In this group both are still pushed up, because both are above the group's mean reward. That is not guaranteed. In a group where most answers are right and clean, a right but mixed answer can fall below the mean and get a negative advantage. The model now learns a little more from the clean one, step after step.

Note also what the sum does to right and wrong answers. Accuracy adds 1, and the language reward adds at most 1. So a right answer never gets a lower reward than a wrong one, but the two can tie. A right answer with language reward 0 gets a reward of 1. So does a wrong answer with language reward 1.

The long version gives the settings of this stage. They are not in v1.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · §3.2.1 · page 7
> [![Training details of the first RL stage in the long version: learning rate 3e-6, KL coefficient 0.001, GRPO clip ratio 10, temperature 1, 16 outputs per question with a maximum length of 32,768, 32 unique questions per step, and the language consistency reward written as Equation 7, the number of target-language words over the number of words](/img/papers/deepseek-r1/p5-long-rl1.png)](/img/papers/deepseek-r1/p5-long-rl1.png)
>
> **What it says:** "we set the learning rate to 3e-6, the KL coefficient to 0.001", the clip ratio $$\varepsilon$$ to 10 and the temperature to 1. "For each question, we sample 16 outputs with a maximum length of 32,768." The language reward is "the proportion of target language words in the CoT", Equation 7.
>
> **What it means:**
>
> These are the numbers v1 leaves out of Part 2's GRPO equation. The group size is 16: each question gets 16 answers, and each answer is compared with the other 15. The KL coefficient $$\beta$$ is 0.001, a very light leash to the reference model. Each answer may run to 32,768 tokens, room for very long thinking.
>
> The clip ratio of 10 is unusual. The PPO paper used 0.2, and most GRPO code keeps that value. A clip of 10 almost turns the clip off. The text after the crop says only that the value "plays a crucial role in training": too low cuts the gradient of many tokens, too high makes training unstable.

## Stage 3: Rejection sampling and SFT {§2.3.3}

<figure class="fig"><svg viewBox="0 0 840 300" role="img" aria-label="The four stages of DeepSeek-R1: cold-start SFT, reasoning RL, rejection sampling with SFT on 800k samples, and RL for all scenarios; stage 3 is highlighted."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="43.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="105.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="105.0" y1="48.0" x2="105.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-ghost" x="463.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="525.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="525.0" y1="48.0" x2="525.0" y2="88.0" marker-end="url(#ah)"/><text class="t-muted" x="595.0" y="72.0" text-anchor="start">a fresh start</text><rect class="box" x="15.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="27.0" y="116.0" text-anchor="start">1  Cold start</text><text class="t-note" x="27.0" y="140.0" text-anchor="start">SFT of V3-Base on</text><text class="t-note" x="27.0" y="158.0" text-anchor="start">thousands of long</text><text class="t-note" x="27.0" y="176.0" text-anchor="start">readable CoT examples</text><line class="grid" x1="25.0" y1="190.0" x2="185.0" y2="190.0"/><text class="t-tick" x="27.0" y="212.0" text-anchor="start">no reward (SFT)</text><line class="edge" x1="197.0" y1="158.0" x2="222.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="225.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="237.0" y="116.0" text-anchor="start">2  Reasoning RL</text><text class="t-note" x="237.0" y="140.0" text-anchor="start">GRPO, as for R1-Zero</text><text class="t-note" x="237.0" y="158.0" text-anchor="start">maths, code, science,</text><text class="t-note" x="237.0" y="176.0" text-anchor="start">logic prompts</text><line class="grid" x1="235.0" y1="190.0" x2="395.0" y2="190.0"/><text class="t-tick" x="237.0" y="212.0" text-anchor="start">rules + language</text><line class="edge-dim" x1="407.0" y1="158.0" x2="432.0" y2="158.0" marker-end="url(#ah)"/><rect class="box-on" x="435.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-on" x="447.0" y="116.0" text-anchor="start">3  Rejection sampling</text><text class="t-note" x="447.0" y="140.0" text-anchor="start">600k reasoning +</text><text class="t-note" x="447.0" y="158.0" text-anchor="start">200k non-reasoning</text><text class="t-note" x="447.0" y="176.0" text-anchor="start">= 800k; SFT of V3-Base</text><line class="grid" x1="445.0" y1="190.0" x2="605.0" y2="190.0"/><text class="t-tick" x="447.0" y="212.0" text-anchor="start">filters, 2 epochs</text><line class="edge" x1="617.0" y1="158.0" x2="642.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="645.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="657.0" y="116.0" text-anchor="start">4  RL, all scenarios</text><text class="t-note" x="657.0" y="140.0" text-anchor="start">reasoning: rules</text><text class="t-note" x="657.0" y="158.0" text-anchor="start">general: reward</text><text class="t-note" x="657.0" y="176.0" text-anchor="start">models</text><line class="grid" x1="655.0" y1="190.0" x2="815.0" y2="190.0"/><text class="t-tick" x="657.0" y="212.0" text-anchor="start">helpful + harmless</text><text class="t-muted" x="420.0" y="246.0" text-anchor="middle">its answers, not its weights</text><line class="edge" x1="735.0" y1="226.0" x2="735.0" y2="258.0" marker-end="url(#ah)"/><rect class="box-1" x="680.0" y="260.0" width="110.0" height="32.0" rx="8"/><text class="t-s1" x="735.0" y="281.0" text-anchor="middle">DeepSeek-R1</text><text class="t-on" x="525.0" y="84.0" text-anchor="middle">you are here</text></svg><figcaption>Stage 3 turns the RL checkpoint into a writer of data, then fine-tunes a fresh copy of DeepSeek-V3-Base on 800k samples.</figcaption></figure>

### What rejection sampling means

The name comes from statistics. Suppose you want random points from a strange shape, but you only know how to draw points from a simple box around it. Throw points into the box at random. Keep the points that land inside the shape, and reject the rest. What you keep is a fair sample of the shape. John von Neumann described this "acceptance-rejection" method in 1951, and it is still a basic tool of Monte Carlo methods.

Language models use the same idea with answers instead of points. The model is the box: it is easy to sample from. "Good answers" are the shape: we cannot sample them directly, but we can check them. So sample many answers, keep the ones that pass the check, and throw away the rest. Then fine-tune on what you kept, and the model learns from its own best work.

Meta used this for Llama 2 in 2023, and DeepSeek's own maths work used it too.

> [!DEFINITION] Rejection sampling (for language models)
> Generate several answers to each prompt and score each one with a check: a rule, a program or a judge model. Keep only those that pass, and use them as training data for SFT. It turns a model that is right some of the time into a dataset that is right all of the time.

> [!PAPER] · §2.3.3 · page 10
> [![Section 2.3.3: when reasoning-oriented RL converges, the resulting checkpoint is used to collect SFT data for the subsequent round; unlike the cold-start data, which primarily focuses on reasoning, this stage incorporates data from other domains to enhance the model's capabilities in writing, role-playing, and other general-purpose tasks](/img/papers/deepseek-r1/p5-rs-intro.png)](/img/papers/deepseek-r1/p5-rs-intro.png)
>
> **What it says:** "When reasoning-oriented RL converges, we utilize the resulting checkpoint to collect SFT (Supervised Fine-Tuning) data for the subsequent round." This stage adds "data from other domains" for "writing, role-playing, and other general-purpose tasks."
>
> **What it means:**
>
> Stage 2 made a strong reasoner, Dev-2. But it trained only on problems with checkable answers. Ask it for a cover letter and it has nothing new to offer. Stage 3 is where the model becomes general.
>
> Note what Dev-2 is used for: to "collect SFT data". It becomes a tool that writes examples. Its weights are not the starting point of the next step.

> [!PAPER] · §2.3.3 · page 10
> [![Reasoning data: reasoning prompts and trajectories from rejection sampling on the RL checkpoint; the previous stage only included data that could be evaluated using rule-based rewards; this stage adds data that uses a generative reward model, feeding the ground-truth and model predictions into DeepSeek-V3 for judgment](/img/papers/deepseek-r1/p5-rs-reasoning.png)](/img/papers/deepseek-r1/p5-rs-reasoning.png)
>
> **What it says:** "We curate reasoning prompts and generate reasoning trajectories by performing rejection sampling from the checkpoint". Stage 2 used only "rule-based rewards", but this stage adds data that uses "a generative reward model by feeding the ground-truth and model predictions into DeepSeek-V3 for judgment."
>
> **What it means:**
>
> RL could only use problems that a program can grade. Rejection sampling can be looser, because it only has to decide keep or drop, once, offline. So a strong model can be the judge. DeepSeek-V3 reads the question, the reference answer and the model's answer, and says correct or incorrect.
>
> This is safer here than in RL, but not risk-free. In RL, the model trains against the judge for thousands of steps and can learn to fool it. That is reward hacking (Part 3). In rejection sampling, the judge filters data once, offline, so the model cannot keep adapting to the judge's weak spots. But the filter still keeps whatever the judge wrongly marks as correct, and SFT then teaches the model those answers. Picking the best of many answers by a judge's score is a known way to select the judge's errors.

> [!DEFINITION] Generative reward model
> A language model used as a judge. It reads a prompt, a reference and an answer, and writes a verdict in words (here, "correct" or "incorrect"). It differs from a classic reward model, which outputs one number from a special head. The long version prints the judge prompt (Listing 4): it asks DeepSeek-V3 for an analysis, then a JSON verdict.

> [!PAPER] · §2.3.3 · page 10
> [![The filters: because the model output is sometimes chaotic and difficult to read, chain-of-thought with mixed languages, long paragraphs, and code blocks is filtered out; for each prompt, multiple responses are sampled and only the correct ones are retained, for about 600k reasoning related training samples](/img/papers/deepseek-r1/p5-rs-filters.png)](/img/papers/deepseek-r1/p5-rs-filters.png)
>
> **What it says:** "we have filtered out chain-of-thought with mixed languages, long parapraphs, and code blocks. For each prompt, we sample multiple responses and retain only the correct ones. In total, we collect about 600k reasoning related training samples."
>
> **What it means:**
>
> Two sieves, one after the other. The first sieve is correctness: wrong answers go. The second sieve is readability: three kinds of messy thinking go, even when the answer is right. Mixed languages you know. A long paragraph is a wall of text with no breaks. A code block inside the thinking of a maths problem is often the model pasting a program instead of reasoning.
>
> The paper gives no thresholds. How long is "long"? How much mixing is too much? It does not say. It also does not say how many answers "multiple" means, or how many answers it sampled to keep 600k. Our experiment below has to choose these numbers itself.

### Our rejection sampling run

We ran the whole stage-3 recipe at toy size on the released DeepSeek-R1-Distill-Qwen-1.5B. It is the smallest model that R1's own 800k samples trained (Part 6), so its answers have R1's shape. We took 10 problems: 5 from the GSM8K test set and 5 from MATH-500, one of each difficulty level, picked with a fixed seed. For each problem we sampled 8 answers with the settings of the paper's own tests: temperature 0.6 and top-p 0.95. The prompt ends with the line "Please reason step by step, and put your final answer within \boxed{}." Each answer could use at most 2,048 new tokens. The run used a Mac with an Apple GPU (MPS).

```python
with torch.no_grad():
    out = model.generate(ids, do_sample=True, temperature=TEMP, top_p=TOP_P, max_new_tokens=MAX_NEW,
                         num_return_sequences=N_SAMPLES, pad_token_id=tok.eos_token_id)
```

First, keep only the correct answers. **Method 1** is our own check: find the last `\boxed{...}`, match its braces by hand, clean both answers, and compare.

```python
def last_boxed(text):
    """The content of the last \\boxed{...}, with nested braces matched by hand."""
    k = text.rfind('\\boxed{')
    if k < 0:
        return None
    i, depth, start = k + len('\\boxed{'), 1, k + len('\\boxed{')
    while i < len(text) and depth:
        depth += {'{': 1, '}': -1}.get(text[i], 0)
        i += 1
    return text[start:i - 1] if depth == 0 else None


def correct_scratch(text, gold):
    pred = last_boxed(text)
    if pred is None:
        return None, False
    a, b = norm(pred), norm(gold)
    if a == b:
        return pred, True
    try:
        return pred, abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return pred, False
```

**Method 2** is the `math-verify` library, which parses both answers into maths and compares them as expressions. The funnel uses Method 2, and the script prints every answer where the two disagree.

```python
def correct_mv(text, gold):
    from math_verify import parse, verify
    try:
        return bool(verify(parse('$' + gold + '$') or parse(gold), parse(text)))
    except Exception:
        return False
```

Then the three filters, on the thinking part only. The mixed-language filter reuses the language reward from stage 2. The paper gives no thresholds, so these are ours. A language reward below 0.99 is "mixed", and a paragraph of more than 120 words is "long".

```python
def paragraph_words(thinking):
    return [len(p.split()) for p in re.split(r'\n\s*\n', thinking) if p.strip()]


def filters(thinking):
    lc, _, _ = lang_reward_scratch(thinking, 'en')
    longest = max(paragraph_words(thinking) or [0])
    return dict(lang=round(lc, 4), longest_para=longest, code='```' in thinking)
```

The run took 11.6 minutes for 80 answers. Here is the score of each group (`results/r1_part5_reject_stdout.txt`):

```text
per problem: correct answers out of 8 (math-verify), mean length in tokens
  gsm8k-1275             correct 8/8   finished 8/8   mean tokens 979
  gsm8k-523              correct 7/8   finished 8/8   mean tokens 1258
  gsm8k-734              correct 4/8   finished 4/8   mean tokens 1695
  gsm8k-1085             correct 8/8   finished 8/8   mean tokens 1429
  gsm8k-59               correct 7/8   finished 7/8   mean tokens 1099
  math500-L1-362         correct 7/8   finished 7/8   mean tokens 1313
  math500-L2-120         correct 0/8   finished 0/8   mean tokens 2048
  math500-L3-396         correct 0/8   finished 0/8   mean tokens 2048
  math500-L4-71          correct 0/8   finished 0/8   mean tokens 2048
  math500-L5-166         correct 0/8   finished 0/8   mean tokens 2048
groups where all 8 rewards are equal (GRPO advantage 0 for every answer): 6 of 10
```

Our limit of 2,048 tokens is the main filter here. On the four harder MATH-500 problems, not one of the 32 answers closed its thinking in time. That is not a fault of the model: the paper lets R1 think for up to 32,768 tokens. It is the price of a toy run on a laptop.

The last line connects back to the cold start. In 6 of our 10 groups, all eight answers got the same reward: two groups all right, four all wrong. GRPO learns nothing from such a group. A raw base model at step 0 is in the "all wrong" case for almost every hard question, which is why a cold start helps.

Now the funnel. Each line is the number of answers left after one more sieve.

```text
the funnel
   80  sampled   (10 problems)
   42  finished (</think> and an end token)   (6 problems)
   41  correct (math-verify)   (6 problems)
   41  no mixed language (language reward >= 0.99)   (6 problems)
   40  no long paragraph (<= 120 words)   (6 problems)
   39  no code block   (6 problems)

among the 41 correct answers: language reward min 1.000; longest paragraph max 122 words; code blocks 1
paragraphs in their thinking: 923, median 26 words, over 120 words: 1
```

<figure class="fig"><svg viewBox="0 0 840 264" role="img" aria-label="Our rejection-sampling funnel: sampled (10 problems x 8) 80, finished thinking 42, correct 41, no mixed language 41, no long paragraph 40, no code block (kept) 39."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="210.0" y="36.0" text-anchor="end">sampled (10 problems x 8)</text><g class="mark"><title>sampled (10 problems x 8): 80</title><rect class="box" x="230.0" y="18.0" width="580.0" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="37.0" text-anchor="middle">80</text><text class="t-tick" x="210.0" y="76.0" text-anchor="end">finished thinking</text><g class="mark"><title>finished thinking: 42</title><rect class="box" x="367.8" y="58.0" width="304.5" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="77.0" text-anchor="middle">42</text><text class="t-tick" x="210.0" y="116.0" text-anchor="end">correct</text><g class="mark"><title>correct: 41</title><rect class="s2" x="371.4" y="98.0" width="297.2" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="117.0" text-anchor="middle">41</text><text class="t-tick" x="210.0" y="156.0" text-anchor="end">no mixed language</text><g class="mark"><title>no mixed language: 41</title><rect class="box" x="371.4" y="138.0" width="297.2" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="157.0" text-anchor="middle">41</text><text class="t-tick" x="210.0" y="196.0" text-anchor="end">no long paragraph</text><g class="mark"><title>no long paragraph: 40</title><rect class="box" x="375.0" y="178.0" width="290.0" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="197.0" text-anchor="middle">40</text><text class="t-tick" x="210.0" y="236.0" text-anchor="end">no code block (kept)</text><g class="mark"><title>no code block (kept): 39</title><rect class="s1" x="378.6" y="218.0" width="282.8" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="237.0" text-anchor="middle">39</text></svg><figcaption>Our rejection-sampling funnel on DeepSeek-R1-Distill-Qwen-1.5B: 80 answers sampled, 42 finished their thinking, 41 were correct, and 39 passed the three readability filters.</figcaption></figure>

The two answer checks did not fully agree: they agree on 35 of the 42 finished answers. All seven differences are on one problem:

```text
  methods disagree on math500-L1-362 #0: ours=False math-verify=True pred='\\dfrac{1}{4}' gold='\\frac14'
```

The model wrote `\dfrac{1}{4}` and the reference says `\frac14`. Both mean one quarter. Our string cleaner turns `\dfrac` into `\frac`, but it does not know that `\frac14` is short for `\frac{1}{4}`. The library math-verify parses both into the number 0.25 and sees they are equal. This is why real pipelines use a parser; the long version names sympy. It is also why the paper adds DeepSeek-V3 as a judge for answers that rules cannot compare.

The readability filters removed only two answers. Every correct answer had a language reward of 1.000: this distilled model was trained on R1's cleaned data, so it already thinks in one language. One answer had a paragraph of 122 words, and one had a code block. The paper's filters bite much harder on a raw RL checkpoint like Dev-2 than on a model that already learned from filtered data.

The kept answers become a tiny SFT file, one JSON record per line, in the chat format that the template of stage 1 reads. Here is the shortest record, with the middle of the thinking cut for space:

```text
{
 "id": "gsm8k-59-7",
 "messages": [
  {
   "role": "user",
   "content": "A raspberry bush has 6 clusters of 20 fruit each and 67 individual fruit scattered across the bush. How many raspberries are there total?\nPlease reason step by step, and put your final answer within \\boxed{}."
  },
  {
   "role": "assistant",
   "content": "<think>\nOkay, so I have this problem about a raspberry bush, and I need to figure out how many raspberries there are in total. Let me read it again: \"A raspberry bush has 6 clusters of 20 fruit each and 67 individual fruit scattered across the bush. How many r [...]  \\times 20 \\text{ raspberries per cluster} = 120 \\text{ raspberries} \\]\n\nAdditionally, there are 67 individual fruits scattered across the bush, each of which is a raspberry. Therefore, the number of raspberries from the scattered fruits is:\n\n\\[ 67 \\text{ individual fruits} \\]\n\nAdding these together gives the total number of raspberries:\n\n\\[ 120 + 67 = 187 \\]\n\nThus, the total number of raspberries is \\(\\boxed{187}\\)."
  }
 ]
}
```

Look at its shape. The thinking opens with `<think>`, reads the problem again, and works in short paragraphs. After `</think>` comes a clean summary with the boxed answer. That is the format of stage 1, written by the model itself. DeepSeek ran this same loop at a scale of about 600k kept answers; we kept 39.

![The terminal output of r1_part5_reject.py: the per-problem scores, the disagreements of the two answer checks, and the funnel](/img/papers/deepseek-r1/p5-reject-run.png)

## The data mix: 600k + 200k = 800k {§2.3.3}

> [!PAPER] · §2.3.3 · page 11
> [![Non-reasoning data: for writing, factual QA, self-cognition, and translation, the DeepSeek-V3 pipeline is adopted and portions of the SFT dataset of DeepSeek-V3 are reused; for some tasks DeepSeek-V3 generates a potential chain-of-thought before answering; for simpler queries such as hello there is no CoT; about 200k samples unrelated to reasoning](/img/papers/deepseek-r1/p5-nonreasoning.png)](/img/papers/deepseek-r1/p5-nonreasoning.png)
>
> **What it says:** For "writing, factual QA, self-cognition, and translation", they "reuse portions of the SFT dataset of DeepSeek-V3." For some tasks, DeepSeek-V3 is asked to "generate a potential chain-of-thought before answering". But "for simpler queries, such as 'hello' we do not provide a CoT in response." In total, "approximately 200k" samples.
>
> **What it means:**
>
> R1 must still write, translate and chat, so it gets examples of those from the data that made DeepSeek-V3 good at them. "Self-cognition" is a small set about the model itself: what is your name, who made you.
>
> The "hello" rule is a lesson in taste. A model that thinks for 500 tokens before saying hello is slow and silly. So some examples teach a short or empty thinking part. The model learns that thinking length should depend on the question. Easy questions get an answer at once; hard ones get long reasoning.

> [!PAPER] · §2.3.3 · page 11
> [![We fine-tune DeepSeek-V3-Base for two epochs using the above curated dataset of about 800k samples](/img/papers/deepseek-r1/p5-800k.png)](/img/papers/deepseek-r1/p5-800k.png)
>
> **What it says:** "We fine-tune DeepSeek-V3-Base for two epochs using the above curated dataset of about 800k samples."
>
> **What it means:**
>
> 600k reasoning samples plus 200k other samples make about 800k. Two epochs means the model reads every sample twice. Note the model name once more: DeepSeek-V3-Base, not Dev-2. The section below explains why.
>
> These 800k samples have a second life. [Part 6](part-6-distillation.md) shows how they fine-tune small Qwen and Llama models into the distilled R1 models. One of them is the 1.5B model we use on this site.

The long version gives the split of the 800k by domain. Maths and code are three quarters of it.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · Table 5 · page 27
> [![Table 5 of the long version, data statistics of SFT data: Math 395,285 samples with 6,094.2 average tokens, Code 211,129 with 7,435.7, STEM 10,124, Logic 10,395, General 177,812 with 1,419.8, total 804,745 samples with 5,355.3 average tokens](/img/papers/deepseek-r1/p5-long-table5.png)](/img/papers/deepseek-r1/p5-long-table5.png)
>
> **What it says:** Math 395,285 samples, Code 211,129, STEM 10,124, Logic 10,395, General 177,812. Total 804,745 samples, with 5,355.3 tokens on average.
>
> **What it means:**
>
> The "about 800k" of v1 is 804,745 exactly. A general sample is short: 1,419.8 tokens on average, against more than 6,000 for maths and code. Long reasoning is most of what the model reads in this stage.
>
> The same appendix says that almost every sample is a single turn (about 1.0 rounds). The authors note that this may limit R1 in long conversations, a weakness the v1 conclusion also lists.

### Why stage 3 starts again from V3-Base

<figure class="fig"><svg viewBox="0 0 840 250" role="img" aria-label="Stage 3 does not continue from the RL checkpoint. The checkpoint only writes data; a fresh copy of DeepSeek-V3-Base is fine-tuned on that data."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="15.0" y="30.0" width="140.0" height="40.0" rx="8"/><text class="t-tick" x="85.0" y="55.0" text-anchor="middle">V3-Base</text><line class="edge" x1="157.0" y1="50.0" x2="187.0" y2="50.0" marker-end="url(#ah)"/><rect class="box" x="175.0" y="30.0" width="140.0" height="40.0" rx="8"/><text class="t-tick" x="245.0" y="55.0" text-anchor="middle">cold-start SFT</text><line class="edge" x1="317.0" y1="50.0" x2="347.0" y2="50.0" marker-end="url(#ah)"/><rect class="box-ghost" x="335.0" y="30.0" width="140.0" height="40.0" rx="8"/><text class="t-tick" x="405.0" y="55.0" text-anchor="middle">R1 Dev-1</text><line class="edge" x1="477.0" y1="50.0" x2="507.0" y2="50.0" marker-end="url(#ah)"/><rect class="box" x="495.0" y="30.0" width="140.0" height="40.0" rx="8"/><text class="t-tick" x="565.0" y="55.0" text-anchor="middle">reasoning RL</text><line class="edge" x1="637.0" y1="50.0" x2="667.0" y2="50.0" marker-end="url(#ah)"/><rect class="box-2" x="655.0" y="30.0" width="140.0" height="40.0" rx="8"/><text class="t-tick" x="725.0" y="55.0" text-anchor="middle">R1 Dev-2</text><text class="t-label" x="15.0" y="18.0" text-anchor="start">weights that learn</text><line class="edge" x1="725.0" y1="72.0" x2="725.0" y2="112.0" marker-end="url(#ah)"/><rect class="box-2" x="600.0" y="114.0" width="225.0" height="40.0" rx="8"/><text class="t-tick" x="712.0" y="132.0" text-anchor="middle">sample many answers, keep</text><text class="t-tick" x="712.0" y="147.0" text-anchor="middle">the correct, readable ones</text><text class="t-muted" x="835.0" y="98.0" text-anchor="end">Dev-2 stops here</text><rect class="box-ghost" x="15.0" y="190.0" width="140.0" height="40.0" rx="8"/><text class="t-tick" x="85.0" y="215.0" text-anchor="middle">V3-Base</text><line class="edge" x1="157.0" y1="210.0" x2="187.0" y2="210.0" marker-end="url(#ah)"/><rect class="box" x="175.0" y="190.0" width="140.0" height="40.0" rx="8"/><text class="t-tick" x="245.0" y="215.0" text-anchor="middle">SFT, 2 epochs</text><line class="edge" x1="317.0" y1="210.0" x2="347.0" y2="210.0" marker-end="url(#ah)"/><rect class="box-ghost" x="335.0" y="190.0" width="140.0" height="40.0" rx="8"/><text class="t-tick" x="405.0" y="215.0" text-anchor="middle">R1 Dev-3</text><line class="edge" x1="477.0" y1="210.0" x2="507.0" y2="210.0" marker-end="url(#ah)"/><rect class="box" x="495.0" y="190.0" width="140.0" height="40.0" rx="8"/><text class="t-tick" x="565.0" y="215.0" text-anchor="middle">RL, all scenarios</text><line class="edge" x1="637.0" y1="210.0" x2="667.0" y2="210.0" marker-end="url(#ah)"/><rect class="box-1" x="655.0" y="190.0" width="140.0" height="40.0" rx="8"/><text class="t-s1" x="725.0" y="215.0" text-anchor="middle">DeepSeek-R1</text><text class="t-label" x="15.0" y="178.0" text-anchor="start">a second start from the same base</text><path class="edge-2" d="M600,134 H245 V186" marker-end="url(#ah-2)"/><text class="t-s2" x="420.0" y="128.0" text-anchor="middle">600k + 200k from V3 = 800k samples</text></svg><figcaption>The weights of the RL checkpoint Dev-2 stop at stage 2. Dev-2 only writes data. A fresh copy of DeepSeek-V3-Base learns from that data, together with 200k samples from DeepSeek-V3. Checkpoint names are from the long version.</figcaption></figure>

This is the most surprising choice in the section. Dev-2 is the best reasoner so far. Why not fine-tune Dev-2 on the 800k samples and continue? The paper does not say. Here is our reading, built from facts in the paper.

**The data carries the skill.** The 600k reasoning samples are Dev-2's best answers, checked and cleaned. A model that learns to write them has learned what Dev-2 can do, without Dev-2's weights. Part 6 proves that this works: the same data turns a 1.5B Qwen model into a strong reasoner with SFT alone. If the data can carry the skill into a different model, it can carry it into a fresh copy of the same base.

**The weights carry side effects.** Dev-2 spent thousands of RL steps on maths, code, science and logic prompts only. RL also pushes a model's style in odd directions, and stage 2 paid "a slight degradation" for the language reward. Fine-tuning Dev-2 would keep all of that and then add writing on top. Starting from the base gives one clean training run in which reasoning and general skills learn side by side, from data chosen on purpose.

**A clean mix is easier to control.** With one SFT run on 800k known samples, the authors decide the exact mix. They choose how much maths, how much writing, and which answers have no thinking at all. Each fine-tuning stage on top of another can erase earlier skills. One run from the base avoids that chain of stages.

A teacher analogy helps. Dev-2 is a brilliant but odd student who has only done exam problems for a year. Instead of sending that student to writing classes, you ask the student to write a clean answer book. Then a new student learns from the answer book and from a writing course at the same time. The second student ends up with the skill and none of the odd habits. Table 3 above supports this: Dev-3 scores 78.1 on AIME, above Dev-2's 74.0, and 62.1 on AlpacaEval 2.0, above Dev-2's 55.8.

## Stage 4: RL for all scenarios {§2.3.4}

<figure class="fig"><svg viewBox="0 0 840 300" role="img" aria-label="The four stages of DeepSeek-R1: cold-start SFT, reasoning RL, rejection sampling with SFT on 800k samples, and RL for all scenarios; stage 4 is highlighted."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="43.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="105.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="105.0" y1="48.0" x2="105.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-ghost" x="463.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="525.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="525.0" y1="48.0" x2="525.0" y2="88.0" marker-end="url(#ah)"/><text class="t-muted" x="595.0" y="72.0" text-anchor="start">a fresh start</text><rect class="box" x="15.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="27.0" y="116.0" text-anchor="start">1  Cold start</text><text class="t-note" x="27.0" y="140.0" text-anchor="start">SFT of V3-Base on</text><text class="t-note" x="27.0" y="158.0" text-anchor="start">thousands of long</text><text class="t-note" x="27.0" y="176.0" text-anchor="start">readable CoT examples</text><line class="grid" x1="25.0" y1="190.0" x2="185.0" y2="190.0"/><text class="t-tick" x="27.0" y="212.0" text-anchor="start">no reward (SFT)</text><line class="edge" x1="197.0" y1="158.0" x2="222.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="225.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="237.0" y="116.0" text-anchor="start">2  Reasoning RL</text><text class="t-note" x="237.0" y="140.0" text-anchor="start">GRPO, as for R1-Zero</text><text class="t-note" x="237.0" y="158.0" text-anchor="start">maths, code, science,</text><text class="t-note" x="237.0" y="176.0" text-anchor="start">logic prompts</text><line class="grid" x1="235.0" y1="190.0" x2="395.0" y2="190.0"/><text class="t-tick" x="237.0" y="212.0" text-anchor="start">rules + language</text><line class="edge-dim" x1="407.0" y1="158.0" x2="432.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="435.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="447.0" y="116.0" text-anchor="start">3  Rejection sampling</text><text class="t-note" x="447.0" y="140.0" text-anchor="start">600k reasoning +</text><text class="t-note" x="447.0" y="158.0" text-anchor="start">200k non-reasoning</text><text class="t-note" x="447.0" y="176.0" text-anchor="start">= 800k; SFT of V3-Base</text><line class="grid" x1="445.0" y1="190.0" x2="605.0" y2="190.0"/><text class="t-tick" x="447.0" y="212.0" text-anchor="start">filters, 2 epochs</text><line class="edge" x1="617.0" y1="158.0" x2="642.0" y2="158.0" marker-end="url(#ah)"/><rect class="box-on" x="645.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-on" x="657.0" y="116.0" text-anchor="start">4  RL, all scenarios</text><text class="t-note" x="657.0" y="140.0" text-anchor="start">reasoning: rules</text><text class="t-note" x="657.0" y="158.0" text-anchor="start">general: reward</text><text class="t-note" x="657.0" y="176.0" text-anchor="start">models</text><line class="grid" x1="655.0" y1="190.0" x2="815.0" y2="190.0"/><text class="t-tick" x="657.0" y="212.0" text-anchor="start">helpful + harmless</text><text class="t-muted" x="420.0" y="246.0" text-anchor="middle">its answers, not its weights</text><line class="edge" x1="735.0" y1="226.0" x2="735.0" y2="258.0" marker-end="url(#ah)"/><rect class="box-1" x="680.0" y="260.0" width="110.0" height="32.0" rx="8"/><text class="t-s1" x="735.0" y="281.0" text-anchor="middle">DeepSeek-R1</text><text class="t-on" x="735.0" y="84.0" text-anchor="middle">you are here</text></svg><figcaption>Stage 4 runs RL on a mix of prompts: rules grade the reasoning prompts, and reward models grade the general ones.</figcaption></figure>

> [!PAPER] · §2.3.4 · page 11
> [![Section 2.3.4: a secondary reinforcement learning stage to improve helpfulness and harmlessness while refining reasoning; rule-based rewards for math, code and logic; reward models to capture human preferences for general data, building on the DeepSeek-V3 pipeline with a similar distribution of preference pairs and training prompts](/img/papers/deepseek-r1/p5-rl-all.png)](/img/papers/deepseek-r1/p5-rl-all.png)
>
> **What it says:** "a secondary reinforcement learning stage aimed at improving the model's helpfulness and harmlessness while simultaneously refining its reasoning capabilities." Reasoning data uses "rule-based rewards". General data uses "reward models to capture human preferences", with "a similar distribution of preference pairs and training prompts" as DeepSeek-V3.
>
> **What it means:**
>
> Stage 3 taught the model to write like a helpful assistant by copying examples. Stage 4 lets it practise with feedback. Each training batch mixes two kinds of prompts, and each kind gets its own judge.
>
> A maths prompt still gets a rule: is the boxed answer right. A prompt like "write a polite reply to my landlord" has no rule. For it, a reward model gives a score that predicts which answer people would prefer. This is the first time in the whole paper that a neural reward model drives RL. Section 2.2.2 avoided it for R1-Zero because of reward hacking, and that risk is why it comes only now, at the very end.

### What a preference reward model is

A preference reward model is a language model with one extra output: a single number, the score of an answer. It is trained on pairs. People (or a strong model) see two answers to one prompt and pick the better one.

The classic training rule is the Bradley-Terry model from 1952. The chance that answer A beats answer B is $$\sigma(r_A - r_B)$$. Here $$\sigma$$ is the sigmoid, $$\sigma(z) = 1/(1 + e^{-z})$$, and $$r_A, r_B$$ are the two scores. A tiny example: if A scores 2 and B scores 1, the gap is 1 and $$\sigma(1) = 0.73$$. So A should win about 73 times in 100. The [Background page](background-the-road-to-r1.md) shows where this came from in RLHF.

> [!DEFINITION] Preference reward model
> A model that reads a prompt and an answer and outputs one number. It is trained so that preferred answers get higher numbers than rejected ones. The Bradley-Terry rule is $$P(A \succ B) = \sigma(r_A - r_B)$$. A score gap of 0 means a coin flip; a large gap means near certainty.

> [!PAPER] · §2.3.4 · page 11
> [![Helpfulness focuses exclusively on the final summary, minimizing interference with the underlying reasoning process; harmlessness evaluates the entire response of the model, including both the reasoning process and the summary](/img/papers/deepseek-r1/p5-helpful-harmless.png)](/img/papers/deepseek-r1/p5-helpful-harmless.png)
>
> **What it says:** "For helpfulness, we focus exclusively on the final summary", "minimizing interference with the underlying reasoning process." "For harmlessness, we evaluate the entire response of the model, including both the reasoning process and the summary".
>
> **What it means:**
>
> Two judges look at two different parts of the answer, and the choice of part is the clever bit. The helpfulness judge reads only the summary. If it also read the thinking, it might reward thinking that looks polished, and RL would push the reasoning toward style over substance.
>
> Keeping the thinking out of view means the judge never scores the reasoning style directly. It does not cut every link. The reward still flows back to all the tokens of the answer, thinking included. And the summary depends on the thinking before it. The paper's own word is "minimizing" the interference, not removing it.
>
> The harmlessness judge reads everything. Harmful content in the thinking is still harmful, because a user can see the thinking. A dangerous plan does not become safe because the summary refuses. So safety checks the whole text.
>
> This matches the chat template we read in stage 1. The summary is the part for people, the part kept in the chat history, and the part the helpfulness judge scores. The thinking is the model's workspace, checked only for safety.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="One answer has a long thinking part and a short summary. The harmlessness judge reads all of it. The helpfulness judge reads only the summary, drawn enlarged."><text class="sk-t sk-c2 sk-b" x="300" y="26" font-size="21" text-anchor="middle">harmlessness judge: reads all of it</text><path class="sk-l2 sk-thick" d="M13.1 39.4 C129.2 41.8, 242.9 41.7, 585.3 39.4 M13.8 39.9 C213.5 42.8, 414.1 42.8, 586 39.7"/><path class="sk-l2 sk-thick" d="M14.6 41.1 C13.7 41.9, 15.1 44.9, 13.8 52.8 M13.9 39.4 C14.2 44.1, 13.7 49.5, 14.2 51.4"/><path class="sk-l2 sk-thick" d="M585.8 40.4 C586.8 41.4, 585.4 45.1, 586.6 51.7 M586.1 40.3 C586 44.3, 586.5 49.5, 586.5 52.5"/><path class="sk-f4" d="M26 58L398 58Q410 58 410 70L410 120Q410 132 398 132L26 132Q14 132 14 120L14 70Q14 58 26 58Z"/><path class="sk-l4" d="M25 57.8 C99.6 62, 175.1 61.4, 396.7 59.3 M26.3 57.8 C105 59.5, 184.8 59.7, 397.5 58.4 M398 58 C404.4 59.5, 410.6 63.1, 411.7 70.8 M396.1 57.9 C407.7 57.6, 410.4 59.7, 412 69.9 M410.9 69.2 C407.7 82.8, 410.5 101, 409.1 122 M410 70.6 C409.2 86.5, 411 103.3, 410.7 120.2 M410 120 C410.3 127.2, 408.1 134, 397 131 M410.9 118.7 C410.9 126.5, 405 130.2, 397.2 132.7 M397.9 133.3 C309.4 130.6, 222.9 130.6, 27.3 131 M397.6 132.6 C269.9 132.1, 140.7 132, 26.2 132.1 M26 132 C16.8 132.4, 15.9 127, 13.2 121.5 M26.6 130.5 C19.8 131.7, 15.8 128.5, 15.5 119.2 M14.9 120.8 C15.3 110.7, 14 96.9, 15.6 68.4 M13.4 120.8 C15.2 105.3, 14.3 89.9, 13 71 M14 70 C16 61, 17.2 58.5, 28.2 57.3 M16.1 69.5 C15.1 62.8, 18.8 56.7, 27.9 57.9 M26 58 C26 58, 26 58, 26 58 M26 58 C26 58, 26 58, 26 58"/><text class="sk-t sk-b" x="212" y="89" font-size="20" text-anchor="middle">thinking</text><text class="sk-t sk-cq" x="212" y="114.6" font-size="19.5" text-anchor="middle">long, with false starts</text><path class="sk-f3" d="M430 58L574 58Q586 58 586 70L586 120Q586 132 574 132L430 132Q418 132 418 120L418 70Q418 58 430 58Z"/><path class="sk-l3" d="M431.6 56.5 C459.3 58.4, 489.6 58.6, 573.2 58.3 M431 59 C464.7 57.6, 498.7 57.3, 573.6 58.3 M574 58 C583.1 59, 586.8 62.1, 588 72 M575.7 57.7 C580 59.3, 584.6 60.7, 588.5 69.1 M587.2 69.8 C586.1 82.4, 585.2 94.3, 587.9 121.9 M587 70.8 C586.5 84.1, 586.3 98.3, 585.3 119.2 M586 120 C583.9 130, 583.7 131.8, 573.2 132.9 M586.7 121 C584.3 128.1, 583.1 134.4, 575.4 132 M572.4 130.6 C534.5 135.6, 500.6 134.8, 432.2 130.8 M574.9 133 C518.3 133.1, 464.1 132.1, 429.3 132.3 M430 132 C421.4 130.5, 419.9 129.7, 416 120.9 M431.7 130.6 C424.2 130.9, 415.7 128.3, 415.8 121.8 M417.9 122 C417.1 100.8, 417.1 82.6, 420 68.9 M418.2 119.2 C417.6 110.2, 417.8 98.8, 418.8 69.7 M418 70 C416 61.5, 422.2 59.2, 429.5 59.2 M416.1 68.8 C418.9 61.6, 421.1 59.3, 430.3 55.7 M430 58 C430 58, 430 58, 430 58 M430 58 C430 58, 430 58, 430 58"/><text class="sk-t sk-b" x="502" y="101.8" font-size="20" text-anchor="middle">summary</text><path class="sk-l3 sk-dash" d="M418.2 137.2 C351.7 146.3, 288.1 159.3, 96.4 195 M417.4 136.1 C335.8 152.5, 253.2 167.2, 96 196"/><path class="sk-l3 sk-dash" d="M585.1 136.6 C585.2 147, 586.2 161.7, 587.9 197.2 M585.5 135.4 C584.9 153.3, 584.3 168.4, 586.5 195.8"/><path class="sk-f3" d="M108 200L574 200Q586 200 586 212L586 280Q586 292 574 292L108 292Q96 292 96 280L96 212Q96 200 108 200Z"/><path class="sk-l3 sk-hatch" d="M99.2 202.8 C99.2 202.8, 99.2 202.8, 99.2 202.8 M99.2 202.8 C99.2 202.8, 99.2 202.8, 99.2 202.8 M97.6 218.2 C104.7 210.4, 108 207.4, 111.8 200.7 M98.3 216.3 C102.2 212.1, 106.7 208.3, 110.3 202.3 M98.4 231.5 C108 221.8, 116.3 212.4, 121.8 202.6 M98.5 230.7 C106.7 221.7, 117.1 211.5, 121.7 204.2 M97.6 244.8 C105.3 234.9, 117 224, 134 202 M98.6 244.1 C113.3 228.7, 126.1 213.6, 133.6 203.5 M97.3 257.8 C109.1 244.5, 121 231, 147.4 204.4 M99.6 257.3 C116.1 241, 132.5 221.7, 147.2 203.6 M98.3 270.9 C120.3 251.3, 137.6 230.3, 156.9 203.8 M98.8 272.5 C114.7 253.3, 130.9 236.1, 158 203.2 M97.7 286.4 C114 267.1, 128.9 246.7, 171.7 202.2 M100.3 285.3 C119.4 261.8, 139 239.7, 170.4 202.3 M106.1 287.9 C122.6 271, 142.5 251.3, 182.3 204.6 M107.1 288.7 C129.9 264.1, 151.9 238, 182.5 203.3 M119.8 290.2 C139.3 267.1, 155.4 245, 192.3 203.4 M119.9 289 C143.1 262.4, 165.9 235.4, 195 203.6 M129.9 291.3 C161.8 256.5, 188.3 222.5, 205.1 202 M131.8 288.3 C149.7 268.5, 166.7 247.7, 206.8 202.4 M141.8 290.1 C162 270.3, 179.5 246.9, 217.5 201.8 M143.5 288 C163.2 269.3, 180.8 248.4, 218.1 203.9 M154.2 287.7 C179.3 261.3, 207.2 230.5, 228.2 204.4 M154.7 289.8 C182.6 256.1, 212.9 223, 231.1 202 M168.2 289.3 C188.1 265, 207.9 245.3, 243.9 203.6 M166.4 289.9 C192.5 261.2, 217.6 232.3, 242.9 201.6 M180.7 291.3 C203.1 264.1, 224.1 238.7, 253.5 204.6 M179.8 288.5 C196.8 269.9, 215 251.2, 253.8 203 M188.9 287.8 C221.1 255.2, 252.1 223.9, 267.9 203.4 M190.1 289.8 C217.9 258.8, 244.7 226.1, 265.8 203.8 M204.5 289.2 C225.3 262.6, 249.2 236.5, 278.4 205.2 M204.1 288.5 C219.6 268.7, 239.4 248.1, 276.7 202.1 M215.1 288.2 C231 269.3, 252.7 246.1, 291.7 204 M214.7 288.8 C239.6 259.8, 264.6 230.4, 289.5 203.7 M224.3 288 C250.9 260.4, 270.7 233.4, 300.3 201.5 M226.6 289.3 C247 265.9, 268.2 241.8, 302.8 203.4 M240.2 289.4 C257.8 267.8, 274.9 244.7, 315.1 203.1 M239 290.3 C266.6 256.6, 296.9 223, 314 203.7 M249.4 288.8 C274.9 263.2, 300.2 233.1, 327 201.5 M250.4 290 C276.2 259.6, 303 229.5, 324.6 203.1 M261.8 287.6 C287.8 257.6, 313.7 228.3, 337.4 204.7 M262.9 289.9 C284.8 264.2, 306.4 239.4, 337.1 203.2 M273.2 288.2 C291.2 269.2, 311.5 248.2, 347.8 201.5 M273.6 289.6 C296 266, 316 245.2, 348.6 202.6 M288.1 291.3 C305.9 265, 331 237.7, 359.3 203 M285 290.5 C310.1 259.8, 334.4 233.8, 360.5 204 M297.6 288.3 C312.6 275, 327.7 256, 374 203.8 M299 289.1 C313.6 270.2, 328.9 252.2, 373.4 202.1 M308.7 288.8 C327.8 269.4, 343.9 251.1, 383.5 200.5 M311 289.2 C326.5 271.5, 344.4 250.3, 385.5 202.8 M321.5 291 C342.2 266.9, 359 245.8, 396.5 201.3 M321.7 289 C345.7 260.5, 372 231.7, 396.2 202.5 M335.3 287.7 C348 271.6, 366.8 254.6, 407.9 201.4 M334.3 288.7 C350.2 270.3, 367.8 250.4, 409.1 203.2 M345.8 288.4 C366.8 266.8, 388.3 242.1, 423.1 201.5 M345.9 289.8 C375.8 257.1, 403.7 224, 421.4 203.3 M359.2 290.2 C380.7 262.3, 403.5 237.1, 431.8 204.8 M358.1 289.9 C373.9 269.7, 389.6 251.1, 433.9 203.7 M370.7 287.8 C390.1 264.7, 409.3 241.8, 443.9 200.6 M368.8 289.5 C391.5 265.2, 412.1 241, 445.6 203 M379.7 287.4 C410.7 259, 438.4 224.2, 455.8 205.4 M381.6 288.4 C409.9 255.6, 439.5 222.3, 455.6 203.5 M393.9 291 C414.5 268.4, 430.5 248.4, 468 202.8 M393.5 290.2 C414.8 261.9, 439 235.7, 468.4 202.8 M404.6 289 C434.7 256.3, 466.8 217.7, 482.7 201.1 M405.1 289 C436.7 256, 466.1 220.8, 480.8 203 M418.4 291.6 C440.8 258.8, 467.2 232.6, 490.8 205 M418.2 290.3 C443.4 262.6, 469 232.7, 492 202.7 M430.5 291.4 C455.1 259.4, 480.7 226.9, 503.9 202.5 M429.6 289.1 C457.6 258.2, 485.2 225.2, 505 202.4 M440.8 290.2 C467.1 259.5, 495.7 231, 516.3 201.4 M441 289 C457 270.3, 474.9 249.5, 515.6 203.6 M453.1 287.8 C469.1 273.3, 483.4 252.5, 528.2 203.8 M452.5 288.6 C478.9 260.5, 502.9 233.6, 527.9 203.7 M463.9 287.1 C487.1 264.1, 510.4 237.2, 541.4 203.3 M464.6 290.1 C495.1 256.3, 524.2 221.6, 541.1 202.8 M476.6 290.8 C496.2 265.7, 519.2 244.6, 552.5 203.3 M476.3 288.8 C503.3 255.5, 531.9 224, 552.9 202.2 M490.1 288.6 C514.8 257.7, 543.5 227.1, 562.1 201.3 M488.9 290.4 C507.7 267.1, 528 246.6, 564.3 202.8 M502.6 290.3 C516.9 271.4, 533.9 250.9, 575.5 203 M500.1 289.1 C519.6 268, 539 245.3, 577 201.8 M514.4 291.2 C535.1 260.6, 559.6 236.7, 582.9 206.2 M513.4 288.5 C541.1 257, 567.4 226, 584.3 208.1 M523.1 291.1 C543.7 267.9, 562.7 243.6, 583.8 220.9 M525.6 290.3 C539.3 274.4, 552 256.7, 582.3 222.8 M538.3 291.2 C547.5 274, 559.6 262.5, 582.5 235.2 M537.4 289.6 C553.5 269.3, 570.5 251.4, 584.3 235 M547.7 290.5 C559.4 280.5, 565.7 266.9, 581.9 249.3 M549.2 289.2 C556.6 279.8, 565.8 268.6, 582.9 249 M558.3 290.7 C569 281.8, 574.4 274.5, 585.1 264.8 M560.2 289.8 C566.4 280.8, 574.1 273.8, 583.2 263.2 M573.9 289.8 C578.5 282.9, 581.5 281.3, 582.7 278.4 M572.2 290.3 C574.8 285.8, 579.7 281.6, 583.4 276.1"/><path class="sk-l3" d="M108.4 199.2 C200.8 203.4, 294.3 201.7, 574 200.9 M108.1 200 C257.5 198.8, 406.1 198.5, 573.6 199.6 M574 200 C580.7 199, 587.9 204.5, 585.2 210 M572.3 198.7 C580.7 198.1, 587.8 201.8, 585.2 213.1 M584 214.2 C586.9 235.8, 584.4 257.7, 585.8 281.8 M586.6 211.3 C586.9 231.4, 587.4 250.7, 586.5 279.7 M586 280 C587.5 287.9, 581.9 291.7, 573.7 291.7 M586.2 281.4 C583.6 289.5, 581.7 290.6, 574.1 294.2 M574.4 293 C408.7 289.4, 244.3 289.4, 109 292.4 M574.3 292.4 C425.3 293.2, 276.5 293.2, 108 292.4 M108 292 C101.5 291.5, 97.8 287.6, 98.1 278.9 M110 290.9 C98.9 292.8, 97.4 287.5, 94.4 282.5 M96.3 278 C96.6 266, 96.9 248.4, 95.1 212.9 M96.8 279.5 C96.9 262.9, 96.7 245.3, 95.1 212.9 M96 212 C95.6 205.7, 99.9 199.7, 110.1 200 M95.8 212.3 C96.4 204, 102.5 201.8, 107 198.7 M108 200 C108 200, 108 200, 108 200 M108 200 C108 200, 108 200, 108 200"/><text class="sk-t sk-b" x="341" y="240" font-size="20" text-anchor="middle">helpfulness judge</text><text class="sk-t" x="341" y="265.6" font-size="20" text-anchor="middle">reads only the summary</text><text class="sk-t" x="300" y="332" font-size="20" text-anchor="middle">The thinking is checked only for safety,</text><text class="sk-t sk-b" x="300" y="360" font-size="20" text-anchor="middle">never scored for style.</text></svg><figcaption>In short: one answer is a long thinking part and a short summary. The harmlessness judge reads all of it. The helpfulness judge reads only the summary, so it never scores the style of the thinking.</figcaption></figure>

The long version tells how these reward models were built. The details below are from that version.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · §3.1 · page 7
> [![The helpful and safety reward models of the long version: preference pairs judged by querying DeepSeek-V3 four times with random A and B positions to mitigate positional bias, 66,000 data pairs, a reward head on the DeepSeek-R1 architecture; the safety reward model uses 106,000 prompts labelled safe or unsafe and a point-wise method](/img/papers/deepseek-r1/p5-long-rm.png)](/img/papers/deepseek-r1/p5-long-rm.png)
>
> **What it says:** For each pair, "we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias." They "curated 66,000 data pairs". The model has "a reward head". The safety model uses "106,000" prompts labelled safe or unsafe and a "point-wise" method.
>
> **What it means:**
>
> The helpfulness labels came from DeepSeek-V3 as a judge, not from people. A judge model tends to prefer whichever answer it sees first. Asking four times with the order shuffled, and averaging, cancels that. They also kept only pairs with a clear winner. Chosen and rejected answers have about the same length, so the reward model cannot learn "longer is better".
>
> The two models learn in two ways. Helpfulness is pairwise, the Bradley-Terry way: which of two answers is better. Safety is point-wise: is this one answer safe or not. A safety question has an absolute answer; helpfulness is easier to judge by comparison.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · §3.2.2 · page 8
> [![The second RL stage of the long version: the reward is the sum of a reasoning reward, a general reward and a language reward; the reasoning reward is the rule reward; the general reward is the reward model score plus the format reward; a reduced temperature of 0.7; 1,700 training steps, with general instruction data and preference rewards only in the final 400 steps, because more steps with the model-based reward may lead to reward hacking](/img/papers/deepseek-r1/p5-long-rl2.png)](/img/papers/deepseek-r1/p5-long-rl2.png)
>
> **What it says:** $$\text{Reward} = \text{Reward}_{\text{reasoning}} + \text{Reward}_{\text{general}} + \text{Reward}_{\text{language}}$$. The stage uses "a reduced temperature of 0.7" and has "1,700 training steps", with preference rewards used "exclusively in the final 400 steps", because more steps "may lead to reward hacking".
>
> **What it means:**
>
> The reward is again a plain sum, now of three parts. A reasoning prompt gets the rule reward. A general prompt gets the reward model's score plus a format reward. Every answer also gets the language reward of stage 2.
>
> The schedule shows how much the authors fear reward hacking. The reward models act for only the last 400 of 1,700 steps. The long version's appendix shows why: with longer training on the helpfulness reward model, the reward kept rising while the real Codeforces score fell. The model was learning to please the judge, not to help. A short, late dose of the reward model gives the polish without the damage.

What did the last stage buy? The long version's Table 3 (above) shows it. From Dev-3 to R1, AIME moves only from 78.1 to 79.8, but AlpacaEval 2.0 goes from 62.1 to 87.6 and ArenaHard from 75.6 to 92.3. Reasoning was mostly done by stage 3. Stage 4 made R1 pleasant to talk to.

> [!TAKEAWAYS]
> - R1 is built in four stages: cold-start SFT, reasoning RL, rejection sampling with SFT, and RL for all scenarios. Two SFT stages plant behaviour; two RL stages grow it.
> - The cold start is "thousands" of long, readable chains of thought, mostly R1-Zero's own answers, filtered and cleaned. It avoids RL's slow, noisy start from a raw base model.
> - The readable format is `|special_token|<reasoning_process>|special_token|<summary>`. In the released models the special tokens are `<think>` and `</think>`, and the chat template opens every answer with `<think>`.
> - Stage 2 adds a language consistency reward: the share of thinking words in the question's language. It is summed with the accuracy reward and costs a little accuracy for readability.
> - Stage 3 samples many answers from the RL checkpoint and keeps the correct ones, graded by rules or by DeepSeek-V3 as a judge. Filters remove mixed languages, long paragraphs and code blocks: about 600k samples.
> - About 200k non-reasoning samples come from the DeepSeek-V3 pipeline. Simple queries like "hello" get no chain of thought. DeepSeek-V3-Base is fine-tuned on the 800k for two epochs.
> - Stage 3 restarts from DeepSeek-V3-Base, not from the RL checkpoint. The data carries the skill; the same 800k later trains the distilled models.
> - Stage 4 uses rule rewards for reasoning and reward models for general prompts. Helpfulness is judged on the summary only, harmlessness on the whole response.
> - Our toy run of stage 3 on the 1.5B distilled model kept 39 of 80 answers. Our 2,048-token limit removed most; the three filters removed only two, because the model already learned from filtered data.

## The paper and the code

[Paper (arXiv 2501.12948)](https://arxiv.org/abs/2501.12948) · [Official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [Our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)
