---
title: "The R1 Pipeline and the Cold Start"
description: "How DeepSeek turned the raw skill of R1-Zero into R1: the four stages, and why a few thousand good examples come before RL."
part: 5
covers: "§1, §1.1, §2.3, §2.3.1"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, rejection-sampling, sft, reward-model]
---

R1-Zero could reason, but its thinking was often hard to read, and it switched between English and Chinese in the middle of a thought. Section 2.3 of the paper is the recipe that aimed to keep the skill, make the thinking readable and mix languages less. This page reads the whole recipe once and then its first stage. The next two pages take [stages 2 and 3](r1-reasoning-rl-and-rejection-sampling.md) and [the data mix with stage 4](r1-data-mix-and-the-last-rl-stage.md).

{{FIG:p5_pipeline|The whole recipe of §2.3. DeepSeek-V3-Base enters twice: at stage 1, and again at stage 3. The dashed arrow carries data, not weights.}}

## The pipeline in one paragraph {§1}

The introduction gives the whole recipe before §2.3 explains it. Read it once now, so the four stages have a place to go.

> [!PAPER] · §1 · page 3
> [![The introduction: R1 begins with thousands of cold-start data to fine-tune DeepSeek-V3-Base, then reasoning-oriented RL like R1-Zero, then new SFT data through rejection sampling on the RL checkpoint, combined with supervised data from DeepSeek-V3, to retrain DeepSeek-V3-Base, then an additional RL process with prompts from all scenarios](/img/papers/deepseek-r1/p5-intro-pipeline.png)](/img/papers/deepseek-r1/p5-intro-pipeline.png)
>
> **What it says:** "we begin by collecting thousands of cold-start data to fine-tune the DeepSeek-V3-Base model." Then "reasoning-oriented RL like DeepSeek-R1-Zero." Near convergence, "we create new SFT data through rejection sampling on the RL checkpoint", add data from DeepSeek-V3, "and then retrain the DeepSeek-V3-Base model." Last, "an additional RL process, taking into account prompts from all scenarios."
>
> **What it means:**
>
> Stage 1 shows the model a few thousand examples. Stage 2 lets it write answers and scores them. Stage 3 keeps the good answers and trains a fresh base model on them. Stage 4 adds a score for what people prefer.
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
> This division is the main design idea of the section. SFT is cheap and fast, but it learns only from what the examples show. RL can find new behaviour, but it needs a starting point where good answers already happen sometimes. So the recipe switches between the two, and each one prepares the ground for the next.

## Two questions after R1-Zero {§2.3}

[Part 4](part-4-r1-zero-and-the-aha-moment.md#drawback-of-deepseek-r1-zero) ended with R1-Zero's two problems: poor readability and language mixing. Section 2.3 opens with two questions that come straight from them.

> [!PAPER] · §2.3 · page 9
> [![Section 2.3: two natural questions arise: can reasoning performance be further improved or convergence accelerated by incorporating a small amount of high-quality data as a cold start, and how can we train a user-friendly model that produces clear and coherent Chains of Thought and strong general capabilities; the pipeline consists of four stages](/img/papers/deepseek-r1/p5-two-questions.png)](/img/papers/deepseek-r1/p5-two-questions.png)
>
> **What it says:** Question 1: "Can reasoning performance be further improved or convergence accelerated by incorporating a small amount of high-quality data as a cold start?" Question 2: "How can we train a user-friendly model that not only produces clear and coherent Chains of Thought (CoT) but also demonstrates strong general capabilities?" The answer is a pipeline of "four stages".
>
> **What it means:**
>
> The first question is about speed and score. R1-Zero needed thousands of RL steps to climb from 15.6% to 71.0% on AIME ([Part 4](part-4-r1-zero-and-the-aha-moment.md)). Could a small push at the start make the climb shorter or higher?
>
> The second question is about people. A model that thinks well but writes a mix of two languages, with no structure, is a research result, not a product. People also ask for emails, stories and translations, not only maths. R1-Zero's base model read such texts in pre-training, but its RL used only reasoning tasks.
>
> Note the order of the answer. Stages 1 and 2 answer the first question. Stages 3 and 4 answer the second. Keep this split in mind; it explains why stage 3 changes so much.

The later long version of the paper (arXiv v2, January 2026, the text behind the Nature article) draws the same pipeline as a picture. It also names the checkpoints between the stages: Dev-1, Dev-2 and Dev-3. We use these names on all three pages.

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

{{FIG:p5_pipeline_1|Stage 1 fine-tunes DeepSeek-V3-Base on a few thousand long, readable chains of thought. There is no reward yet; the model copies examples.}}

### Why RL from a raw base model starts badly

The paper says R1 avoids "the early unstable cold start phase of RL training from the base model". To see why that phase is unstable, recall how GRPO learns ([Part 2](part-2-grpo.md)). For each question it samples a group of answers and scores them. Each answer's advantage is its reward minus the group mean, divided by the group's standard deviation.

Now think of a base model at step 0. It was trained to continue web text, not to answer in a format. Most of its answers to a hard question are wrong, or they never close the `</think>` tag.

Look at the accuracy reward alone. If every answer in a group gets 0, then every answer equals the mean. The formula gives $$0/0$$, and code adds a tiny number below the line to make it 0 ([Part 2](part-2-grpo.md#when-every-answer-gets-the-same-reward)).

So the group teaches nothing about right answers. The same holds if every answer is right. So this reward teaches only in the groups that hold both right and wrong answers. The format reward and the KL term can still change the model in the other groups.

How rare are they? [Part 3](part-3-rewards-and-the-template.md#how-often-does-a-group-teach-anything) derives the chance that a group of $$G$$ answers holds both right and wrong ones. It is $$1 - p^G - (1-p)^G$$, where $$p$$ is the chance that one answer is right.

Take the group of 16 that DeepSeek used. For a question that the model solves 1 time in 100, only 0.149 of the groups teach anything. If a few good examples lift that to 1 time in 10, the share becomes $$1 - 0.1^{16} - 0.9^{16} = 0.815$$. That is about five and a half times as many useful groups, from the same number of sampled answers. The two values of $$p$$ are our examples; the paper reports no such rate.

There is a second problem: a rare signal is also a rough one. Take a group with exactly one right answer. Its rewards are one 1 and $$G - 1$$ zeros, so the mean is $$1/G$$. The average of the squares is $$1/G$$ too, because $$1^2 = 1$$. So the variance is $$1/G - 1/G^2$$, and the standard deviation is $$\sqrt{G-1}/G$$. Now divide the distance from the mean by it:

$$
A_{\text{right}} = \frac{1 - 1/G}{\sqrt{G-1}/G} = \sqrt{G-1}, \qquad A_{\text{wrong}} = \frac{0 - 1/G}{\sqrt{G-1}/G} = -\frac{1}{\sqrt{G-1}} .
$$

$$A$$ is the advantage from [Equation 3](part-2-grpo.md#equation-3-the-group-is-the-baseline). This consequence of it is our own, with a standard deviation that divides by $$G$$. For $$G = 4$$ the values are $$\sqrt{3} = 1.732$$ and $$-0.577$$. For $$G = 16$$ they are 3.873 and -0.258. They always add up to 0: one push of 3.873 against fifteen pushes of 0.258.

So one lucky answer gets the whole upward push. All its tokens share this one advantage: the right idea, but also its odd phrases and its mix of languages. The size of the update can differ from token to token, but the reward does not say which token was the good one.

{{FIG:rk5_lone|In short: 16 answers and only one is right. That one gets an advantage of +3.873, and each of the other fifteen gets -0.258. The whole upward push goes to one lucky answer, and its odd habits can come along.}}

So the first part of training is slow and noisy. The model's style drifts in whatever direction the lucky answers point. R1-Zero lived through this phase. Its odd style, such as mixed languages, may be partly a memory of it. That is our reading, not a claim of the paper.

After its thinking, R1-Zero gave only the final answer, says the long version. The cold-start examples add a short summary with the steps.

The cold-start data is meant to help here. After a short SFT on good examples, a group should be more likely to hold some readable, right answers from RL step one. This SFT ends before RL begins.

> [!DEFINITION] Cold-start data
> A small set of high-quality examples used to fine-tune a model before reinforcement learning starts. For R1 it is "thousands" of long chains of thought in a readable format.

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
> The first three ways are sources of examples, and the fourth repairs them:
>
> 1. **Few-shot prompting.** Show a model one long chain of thought, then ask a new question. The model copies the style.
> 2. **Direct prompting.** Ask a model in words to answer in detail, to reflect and to verify its steps.
> 3. **R1-Zero's own outputs.** Take the answers R1-Zero wrote, and keep the ones that are already readable.
> 4. **Human post-processing.** People clean up the results: fix the language, cut repeats, add a summary.
>
> "Thousands" is a small number for a model of 671 billion parameters. DeepSeek-V3's own SFT set had 1.5 million examples (DeepSeek-V3 report, §5.1). So we read this stage mostly as teaching a shape for reasoning. The examples also show checks and second tries, so some skill can come with the shape.

The later long version describes the recipe in more detail. The words below are from that version, not from v1.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · §B.3.2 · page 21
> [![The cold-start recipe of the long version: thousands of prompts, multiple reasoning trajectories from R1-Zero at temperature 1.0, keep only those with correct final answers and a readable format, sympy for maths, repetition detection and language-mixing filtering, then DeepSeek-V3 refines the reasoning and summaries, with the instruction to translate the thinking process to the same language as the question](/img/papers/deepseek-r1/p5-long-cold-recipe.png)](/img/papers/deepseek-r1/p5-long-cold-recipe.png)
>
> **What it says:** "we generate multiple reasoning trajectories using DeepSeek-R1-Zero with a relatively high temperature of 1.0." They "retain only those with correct final answers and a readable format", use "sympy" to compare maths answers, and apply "repetition detection and language-mixing filtering". DeepSeek-V3 then refines the text, with the instruction "Translate the thinking process to the same language as the question."
>
> **What it means:**
>
> This is a small version of stage 3, run before stage 1. R1-Zero writes many answers; a program keeps the correct ones; filters throw out the messy ones; a strong chat model rewrites what is left. People work at two points: they rewrite a few examples that show the chat model the style, and they check its results at the end.
>
> The cold start is mostly R1-Zero's own thinking, cleaned and translated.
>
> The same appendix adds a reason that v1 does not give. The motivation is "primarily product-driven": people find a first-person thinking style ("I") easier to follow than R1-Zero's "we". The authors also warn that this human style "may elicit unwarranted trust" and that it reflects their design, not human-like intelligence.

### The readable format

> [!PAPER] · §2.3.1 · page 10
> [![The readability advantage: R1-Zero responses may mix multiple languages or lack markdown formatting; the cold-start data includes a summary at the end of each response and filters out responses that are not reader-friendly; the output format is a special token, the reasoning process, a special token and the summary](/img/papers/deepseek-r1/p5-readability.png)](/img/papers/deepseek-r1/p5-readability.png)
>
> **What it says:** R1-Zero's responses "may mix multiple languages or lack markdown formatting". The cold-start data has "a summary at the end of each response" and the authors "filters out responses that are not reader-friendly". The format is `|special_token|<reasoning_process>|special_token|<summary>`.
>
> **What it means:**
>
> The format has two parts with a marker before each. The first part is the reasoning: long, with false starts and checks. The second part is the summary: short, clean, written for the person who asked. A reader can skip the reasoning and read only the summary.
>
> The paper hides the name of the special token. The released models show it: it is `<think>` before the reasoning and `</think>` after it. R1-Zero's template (Part 3) had `<think>` and `<answer>` tags written in plain text. R1 keeps the thinking tag and drops the answer tag: the summary is simply everything after `</think>`.

We can see this format in the released model. The chat template of DeepSeek-R1-Distill-Qwen-1.5B is a short Jinja program inside its tokenizer. We rewrote it in Python, for chats with at most one system message, and compared the two on a two-turn chat.

**Method 1: our own function.** The four markers are fixed strings:

```python
BOS, EOS = '<｜begin▁of▁sentence｜>', '<｜end▁of▁sentence｜>'
USER, ASSISTANT = '<｜User｜>', '<｜Assistant｜>'


def r1_prompt(messages, add_generation_prompt=False):
    """Build the prompt text the way the released template does (system, user and assistant turns; no tools)."""
    system = ''.join(m['content'] for m in messages if m['role'] == 'system')
    out = BOS + system                                       # the system text goes first, with no tag
    for m in messages:
        if m['role'] == 'user':
            out += USER + m['content']
        elif m['role'] == 'assistant':
            content = m['content'].split('</think>')[-1]    # an old answer keeps only the text after its last </think>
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

Three facts come out of this. First, `<think>` and `</think>` are single tokens (151648 and 151649). They do the job of the paper's "|special_token|", although the tokenizer file does not flag them as special tokens.

Second, the template itself writes `<think>\n` at the start of the model's turn. The model starts inside the thinking part. It can still close it at once with `</think>`, so a short or empty thinking part is possible.

Third, a finished old answer keeps only its summary in the chat history. The template cuts everything up to the last `</think>`. If an answer has no `</think>`, because it was cut off, the template keeps all of it, unfinished reasoning included.

So the summary is the part meant for people, and for a finished answer also the part that stays in the conversation.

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
> Read the AIME row first, and remember the figure above: Dev-1 is not R1-Zero plus a cold start. Both start from DeepSeek-V3-Base, on two branches. R1-Zero had a long RL run, 10,400 steps in the long version. Dev-1 had only SFT on a few thousand cold-start examples.
>
> So Dev-1's 59.0 sits below R1-Zero's 77.9, but this is not a before-and-after measurement. It does not show that the cold start took away ability the model already had. It shows two branches: Dev-1 is higher on IF-Eval and lower on AIME. The text of the long version describes Dev-1 the same way: "due to the limited size of the cold-start dataset, Dev1 exhibits a partial degradation in reasoning performance".
>
> Now read IF-Eval, a test of instructions that a program can check, such as a length or a format. Dev-1 scores 71.7, against 46.6 for R1-Zero. It follows instructions better, but it is behind on AIME. Neither test measures how readable the thinking is. And Dev-1 is not behind everywhere: on LiveCodeBench it has 57.5 against 50.0.
>
> Stage 2 closes most of the AIME gap. RL on top of Dev-1 gives Dev-2, which reaches 74.0 on AIME. Dev-3 is the first model of this branch above R1-Zero there, with 78.1. The final R1 reaches 79.8.
>
> One caution. In v1, R1-Zero's AIME pass@1 is 71.0 (Table 2). In this long-version table it is 77.9. The two versions report different R1-Zero numbers; compare numbers only inside one version.

Put three tests together, and the stages become a path:

{{SCENE:ds_r5_map|Each ball is one model of the long version's Table 3. To the right is IF-Eval, up is AIME 2024, and to the back is AlpacaEval 2.0. The R1 branch starts low on AIME with Dev-1. Stage 2 goes up, stage 3 goes up and right, and stage 4 goes mostly to the back. R1-Zero stands alone: strong on AIME, weak on the other two.}}

{{FIG:sk5_bars|In short: two rows of the long version's Table 3, drawn to scale. On AIME 2024 the five models score 77.9 (R1-Zero), 59.0 (Dev-1), 74.0 (Dev-2), 78.1 (Dev-3) and 79.8 (R1). On IF-Eval they score 46.6, 71.7, 72.0, 78.1 and 83.3. Dev-1 follows instructions better than R1-Zero but scores lower on AIME. Dev-2 closes most of that gap, and Dev-3 is the first to pass R1-Zero.}}

> [!TAKEAWAYS]
> - R1 is built in four stages: cold-start SFT, reasoning RL, rejection sampling with SFT, and RL for all scenarios. Two SFT stages plant behaviour; two RL stages grow it.
> - RL from a raw base model can start badly: the accuracy reward teaches only in groups with both right and wrong answers. With 16 answers and a success rate of 1 in 100, that is only 0.149 of the groups.
> - A lone right answer in a group of 16 gets an advantage of 3.873. RL can then also strengthen the odd habits of that one answer.
> - The cold start is "thousands" of long, readable chains of thought. In the long version they are mostly R1-Zero's own answers, filtered and cleaned.
> - The readable format is `|special_token|<reasoning_process>|special_token|<summary>`. In the released 1.5B model the two markers are `<think>` and `</think>`, and the chat template opens every answer with `<think>`.
> - After the cold start alone, Dev-1 follows instructions better than R1-Zero (71.7 against 46.6 on IF-Eval) but scores lower on AIME (59.0 against 77.9).

**Next:** [reasoning RL and rejection sampling](r1-reasoning-rl-and-rejection-sampling.md#stage-2-reasoning-oriented-rl). Stage 2 closes most of the gap on AIME, and stage 3 turns the result into a data set.

<!--PAGE
slug: r1-reasoning-rl-and-rejection-sampling
title: "Reasoning RL and Rejection Sampling"
description: "Stages 2 and 3 of R1: a reward for one language, what it does inside a group, and a small rejection-sampling run with the maths behind it."
covers: "§2.3.2, §2.3.3"
-->

After [the cold start](part-5-the-r1-pipeline.md#stage-1-cold-start), the model has seen clear examples, but on AIME it scores below R1-Zero. This page follows the next two steps. Stage 2 is RL with one extra reward for the language. Stage 3 lets the trained model write many answers and keeps only the good ones.

## Stage 2: Reasoning-oriented RL {§2.3.2}

{{FIG:p5_pipeline_2|Stage 2 runs the R1-Zero recipe on the cold-started model, with one new reward for language consistency.}}

> [!PAPER] · §2.3.2 · page 10
> [![Section 2.3.2: after fine-tuning DeepSeek-V3-Base on the cold start data, we apply the same large-scale reinforcement learning training process as employed in DeepSeek-R1-Zero, focused on coding, mathematics, science, and logic reasoning, which involve well-defined problems with clear solutions](/img/papers/deepseek-r1/p5-rl-reasoning.png)](/img/papers/deepseek-r1/p5-rl-reasoning.png)
>
> **What it says:** "we apply the same large-scale reinforcement learning training process as employed in DeepSeek-R1-Zero." The focus is "coding, mathematics, science, and logic reasoning, which involve well-defined problems with clear solutions."
>
> **What it means:**
>
> Nothing new in the algorithm: GRPO from [Part 2](part-2-grpo.md), with the rule-based rewards from [Part 3](part-3-rewards-and-the-template.md). Two things changed. Instead of the raw base model, RL starts from Dev-1, which was trained on readable chains of thought. And there is one more reward, for the language, which we meet next.
>
> "Well-defined problems with clear solutions" is the condition for rule-based rewards. A maths problem has an answer to compare with a reference: a number, an expression or an equation. A program passes its tests or fails. A program can check the answer, so no neural judge is needed, and there is much less for the model to trick. A rule can still have holes ([Part 3](part-3-rewards-and-the-template.md)).
>
> An essay has no such check. Writing examples enter in stage 3, as SFT data, and stage 4 adds RL with learned judges for such tasks.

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

The v1 text gives this reward in words. The [long version](https://arxiv.org/abs/2501.12948v2) writes it as Equation 7, with the name $$Reward_{language}$$. We shorten the name to $$R_{\text{language}}$$:

$$
R_{\text{language}} = \frac{\text{Num}(\text{Words}_{\text{target}})}{\text{Num}(\text{Words})}
$$

Read it left to right. $$R_{\text{language}}$$ is the language reward, a number from 0 to 1. The top, $$\text{Num}(\text{Words}_{\text{target}})$$, counts the words of the chain of thought that are in the target language. The bottom, $$\text{Num}(\text{Words})$$, counts all its words. Only the thinking part is counted, not the summary.

This is a design choice, not something that can be derived. A share is a natural choice for two reasons. It does not grow with the length of the thinking, and it lies between 0 and 1, like the accuracy reward.

The paper does not say how it counts words. English has spaces between words; Chinese has none. We made one choice and wrote it down. A run of Latin letters is one English word, and each Chinese character is one word. Digits, symbols and punctuation are not words.

This looks at the alphabet and not at the language, so French words would count as English too.

Here is a tiny example: an English question, "What is 15% of 80?", and a thinking part that drifts into Chinese.

{{FIG:p5_lang_words|Our word count on a thinking part that drifts into Chinese. Six of the eleven words are English, so the language reward is 6 / 11 = 0.545.}}

**Method 1: our own word splitter.** Python's `unicodedata` module gives the official Unicode name of a character, if it has one. We use the start of the name to guess the script: "LATIN" for a Latin letter, "CJK UNIFIED IDEOGRAPH" for a Chinese character.

```python
import unicodedata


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

**Method 2: the `regex` library.** This is an extra package (`pip install regex`), not Python's own `re`. It understands Unicode script classes: `\p{Han}` matches a Chinese character and `\p{Latin}` a Latin letter. One pattern finds all the words at once. The two methods can differ on rare characters. The wide letter `Ａ` is Latin for Method 2, but its name starts with "FULLWIDTH", so Method 1 calls it "other".

```python
import regex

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

{{FIG:sk5_line|In short: the four cases on a line from 0 to 1. English thinking for a Chinese question gets 0.000, the drift into Chinese 0.545, Chinese with two English terms 0.857, and English for an English question 1.000. The reward pays for the language of the question, not for English.}}

### Summing the two rewards

> [!PAPER] · §2.3.2 · page 10
> [![The cost of the language reward: ablation experiments show a slight degradation in the model's performance, but this reward aligns with human preferences and makes the output more readable; the accuracy reward and the language consistency reward are directly summed to form the final reward, and RL runs until convergence on reasoning tasks](/img/papers/deepseek-r1/p5-lang-cost.png)](/img/papers/deepseek-r1/p5-lang-cost.png)
>
> **What it says:** "ablation experiments show that such alignment results in a slight degradation in the model's performance, this reward aligns with human preferences, making it more readable." The two rewards are combined "by directly summing them to form the final reward", and RL runs "until it achieves convergence on reasoning tasks."
>
> **What it means:**
>
> This is an honest trade: the authors accept slightly lower scores for text that people can read. They do not say why the scores drop. Maybe some ideas are easier for the model in one language, but nobody tested that here.
>
> "Directly summing" is the simplest way to join two rewards. An answer's reward becomes accuracy (0 or 1) plus language (0 to 1). No weights, no tuning. The v1 paper does not say whether the format reward of R1-Zero is still added. The phrase "the same large-scale reinforcement learning training process" suggests it is. We leave it out: if every answer in a group has the right format, it adds the same number to all and changes no advantage.

How large is the price? The v1 paper gives no numbers. The long version repeats the experiment on a small model, DeepSeek-R1-Distill-Qwen-7B, and draws it as Figure 7. We read the points from the coordinates in the PDF and averaged the last ten, steps 4,100 to 5,000:

| Figure 7, mean of the last ten points | with the language reward | without it |
|---|---|---|
| language consistency | 0.987 | 0.895 |
| LiveCodeBench pass@1 | 0.479 | 0.487 |
| AIME accuracy | 0.594 | 0.606 |

So the reward keeps the language clean. In this window both scores are about one point lower, but the choice of window matters. Over all 50 points, the coding score is 1.4 points lower with the reward, while AIME is 0.4 points higher. The authors call the maths scores comparable and the loss on code slight. There is one run for each line, so these numbers cannot show how much is chance. This is a 7B model, not R1 itself.

Here is the sum as an equation. The symbols are ours; v1 has only the words "directly summing":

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

The advantages come from the same `group_advantages()` function as in [Part 2](part-2-grpo.md#grpo-in-code-two-ways), so the standard deviation divides by $$G - 1$$. That is why accuracy alone gives $$\pm 0.866$$ here and not $$\pm 1$$.

With accuracy alone, the clean answer and the mixed answer get the same push, +0.866. With the sum, the clean one gets +1.097 and the mixed one only +0.449. In this group both are still pushed up, because both are above the group's mean reward. That is not guaranteed, as we see next.

### One mixed answer in a clean group

Take a group where all $$G$$ answers are right, and all but one are clean. The clean ones have the reward 2. The mixed one has $$2 - d$$, where $$d$$ is the share of its words in the wrong language. What is its advantage?

1. The mean reward is $$2 - d/G$$, because one answer in $$G$$ misses $$d$$.
2. The mixed answer lies $$d - d/G = d\,(G-1)/G$$ below the mean. Each clean answer lies $$d/G$$ above it.
3. The squares of these distances add up to $$d^2 (G-1)^2/G^2 + (G-1)\,d^2/G^2 = d^2 (G-1)/G$$.
4. Our code divides that sum by $$G - 1$$ and takes the root, so the standard deviation is $$d/\sqrt{G}$$.

Now divide the distance by the standard deviation. The $$d$$ cancels:

$$
A_{\text{mixed}} = \frac{-d\,(G-1)/G}{d/\sqrt{G}} = -\frac{G-1}{\sqrt{G}}, \qquad A_{\text{clean}} = \frac{d/G}{d/\sqrt{G}} = \frac{1}{\sqrt{G}} .
$$

For four answers with the rewards 2, 2, 2 and 1.545, the mixed one gets $$-3/2 = -1.5$$ and each clean one gets $$+0.5$$. For a group of 16 it is $$-15/4 = -3.75$$ against $$+0.25$$.

This derivation is ours, and its message is a surprise. If only one answer slips, the size of the slip hardly matters. One Chinese word in a hundred is pushed down almost as hard as half a text in Chinese.

"Hardly", because code adds $$10^{-4}$$ to the standard deviation. The advantage is then $$-\frac{G-1}{\sqrt{G}} \cdot \frac{d}{d + 10^{-4}\sqrt{G}}$$. For $$G = 16$$ and $$d = 0.01$$ it is -3.61 in place of -3.75. For a tiny slip of $$d = 0.0001$$ it is only -0.75. So the size cancels when $$d$$ is much larger than $$10^{-4}\sqrt{G}$$.

GRPO divides by the spread of the group. If all answers are right and a single one is mixed, the size of its gap nearly cancels. For a group of 16, that holds when the gap is much larger than 0.0004. What is left is mostly the fact that it is lower. That is why a reward worth at most 1 point can change a style.

The answer was right, and it is still pushed down. That is one way in which readability can cost a little accuracy.

### When a right and a wrong answer tie

What does the sum do to right and wrong answers? Accuracy adds 1, and the language reward adds at most 1. So a right answer never gets a lower reward than a wrong one, but the two can tie. A right answer with language reward 0 gets a reward of 1. So does a wrong answer with language reward 1. Then GRPO cannot tell them apart.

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
> The clip ratio of 10 is unusual. The PPO paper found 0.2 best in its tests, and the GRPO trainer of the TRL library starts from 0.2. A clip of 10 almost turns the clip off, as we compute below. The text after the crop says only that the value "plays a crucial role in training": too low cuts the gradient of many tokens, too high makes training unstable.

What does a clip ratio of 10 allow? The clip of [Equation 1](part-2-grpo.md#equation-1-term-by-term) works on the ratio $$\rho$$, new probability over old probability. We read it for one token, as in DeepSeekMath and in our code. It does not hold the ratio itself. It stops paying for a change once the ratio leaves an interval:

$$
1 - \varepsilon \le \rho \le 1 + \varepsilon: \qquad \varepsilon = 0.2 \Rightarrow [0.8,\ 1.2], \qquad \varepsilon = 10 \Rightarrow [-9,\ 11] .
$$

A ratio of two probabilities is never negative. So with $$\varepsilon = 10$$ the lower limit, -9, can never act. The upper limit acts only when a probability becomes more than 11 times as large as before.

The objective takes the smaller of $$\rho A$$ and the clipped ratio times $$A$$, so each limit works for one sign. For a good answer with $$A = 1$$, a rise from 0.10 to 0.13 has the ratio 1.3. With 0.2 it is paid as 1.2, and there is no more push. With 10 it is paid in full. For a bad answer the lower limit is the one that counts, so with 10 a bad answer is never clipped at all.

R1's printed equation writes the ratio for the whole answer, which is the product of its token ratios. That changes the picture: 300 tokens with a ratio of 1.01 each give $$1.01^{300} = 19.8$$, far above 11. The paper explains its choice of 10 by the gradient of many tokens, which fits the reading for one token.

## Stage 3: Rejection sampling and SFT {§2.3.3}

{{FIG:p5_pipeline_3|Stage 3 turns the RL checkpoint into a writer of data, then fine-tunes a fresh copy of DeepSeek-V3-Base on 800k samples.}}

### What rejection sampling means

The name comes from statistics. Suppose you want random points from a strange shape, but you only know how to draw points from a simple box around it. Throw points into the box at random. Keep the points that land inside the shape, and reject the rest. What you keep is a fair sample of the shape. 

{{FIG:rk5_box|In short: throw ten points into a box. Four land inside the shape and are kept, and six are rejected. The kept points are a fair sample of the shape. For a language model, the box is the model and the shape is "good answers".}}

Language models use the same idea with answers instead of points. The model is the box: it is easy to sample from. "Good answers" are the shape: we cannot sample them directly, but we can check them. So sample many answers, keep the ones that pass the check, and throw away the rest. Then fine-tune on what you kept, and the model learns from its own best work.

Meta used a form of this for [Llama 2](https://arxiv.org/abs/2307.09288) in 2023. It sampled several answers and kept the one with the best score from a reward model. DeepSeek's [maths paper](https://arxiv.org/abs/2402.03300) of 2024 studies the same idea under the name rejection sampling fine-tuning (RFT).

> [!DEFINITION] Rejection sampling (for language models)
> Generate several answers to each prompt and score each one with a check: a rule, a program or a judge model. Keep only those that pass, and use them as training data for SFT. It turns a model that passes the check some of the time into a data set that passed it every time. The check usually sees only the final answer, so a kept answer can still hold a wrong step.

### What the kept answers look like, in one equation

What does the model learn from data that was filtered like this? The answer is one use of Bayes' rule. Let $$\pi(o \mid q)$$ be the chance that the model writes answer $$o$$ to question $$q$$. Let $$c(o)$$ be the check: 1 if the answer passes and 0 if not.

1. The chance to write $$o$$ **and** keep it is $$\pi(o \mid q)\,c(o)$$.
2. The chance to keep anything at all is the sum of these over all answers. Call it $$p$$. It is the model's pass rate on this question.
3. Among the kept answers, the share of $$o$$ is the first number divided by the second:

$$
P(o \mid q, \text{kept}) = \frac{\pi(o \mid q)\, c(o)}{p}, \qquad p = \sum_{o'} \pi(o' \mid q)\, c(o') .
$$

This is rejection sampling in its simplest form, where the check says only yes or no and every pass is kept. Llama 2's "keep the best one" is a different rule and shifts the proportions toward high scores. A tiny example: the model writes four answers, A, B, C and D, with the chances 0.2, 0.1, 0.4 and 0.3. Only A and B are right. So $$p = 0.3$$, and the kept data has A with $$0.2/0.3 = 0.667$$ and B with $$0.1/0.3 = 0.333$$.

Two things follow. Every answer that fails the check is gone. And A is still twice as common as B, just as before. So the data teaches the model's own way of being right. It cannot teach a solution that the model never writes.

What does it cost? Each try passes with chance $$p$$, so one kept answer takes $$1/p$$ tries on average. That is 3.3 tries here. And if we try only $$n$$ times, all tries fail with chance $$(1-p)^n$$:

$$
\mathbb{E}[\text{tries for one kept answer}] = \frac{1}{p}, \qquad P(\text{at least one kept of } n) = 1 - (1 - p)^n .
$$

With $$p = 0.3$$ and 8 tries, that is $$1 - 0.7^8 = 0.942$$. With $$p = 0.01$$ it is only 0.077. So questions with a low pass rate are less likely to appear in the kept data. In our own run below, four problems drop out, but there every answer to them hit the token limit.

> [!PAPER] · §2.3.3 · page 10
> [![Section 2.3.3: when reasoning-oriented RL converges, the resulting checkpoint is used to collect SFT data for the subsequent round; unlike the cold-start data, which primarily focuses on reasoning, this stage incorporates data from other domains to enhance the model's capabilities in writing, role-playing, and other general-purpose tasks](/img/papers/deepseek-r1/p5-rs-intro.png)](/img/papers/deepseek-r1/p5-rs-intro.png)
>
> **What it says:** "When reasoning-oriented RL converges, we utilize the resulting checkpoint to collect SFT (Supervised Fine-Tuning) data for the subsequent round." This stage adds "data from other domains" for "writing, role-playing, and other general-purpose tasks."
>
> **What it means:**
>
> Stage 2 made a strong reasoner, Dev-2. But it trained only on problems with checkable answers. Its RL gave it no direct practice in writing a cover letter or a translation. Stage 3 adds examples of such tasks.
>
> Note what Dev-2 is used for: to collect data for SFT. It becomes a tool that writes examples. Its weights are not the starting point of the next step.

> [!PAPER] · §2.3.3 · page 10
> [![Reasoning data: reasoning prompts and trajectories from rejection sampling on the RL checkpoint; the previous stage only included data that could be evaluated using rule-based rewards; this stage adds data that uses a generative reward model, feeding the ground-truth and model predictions into DeepSeek-V3 for judgment](/img/papers/deepseek-r1/p5-rs-reasoning.png)](/img/papers/deepseek-r1/p5-rs-reasoning.png)
>
> **What it says:** "We curate reasoning prompts and generate reasoning trajectories by performing rejection sampling from the checkpoint". Stage 2 used only "rule-based rewards", but this stage adds data that uses "a generative reward model by feeding the ground-truth and model predictions into DeepSeek-V3 for judgment."
>
> **What it means:**
>
> Stage 2 used only problems that a program can grade. Rejection sampling can be looser, because it only has to decide keep or drop, once, offline.
>
> So a strong model can be the judge. DeepSeek-V3 reads the question, the reference answer and the model's answer, and says correct or incorrect.
>
> This is safer here than in RL, but not risk-free. In RL, the model trains against the judge for thousands of steps and can learn to fool it. That is reward hacking (Part 3). In rejection sampling, the judge filters data once, offline, so the model cannot keep adapting to the judge's weak spots. But the filter still keeps whatever the judge wrongly marks as correct, and SFT then teaches the model those answers. We put a number on that after this box.

How many wrong answers does an imperfect judge let in? Say a share $$p$$ of the sampled answers is right. The judge accepts a right answer with chance $$t$$ and a wrong one with chance $$f$$. Of all the answers, $$p\,t$$ are right and kept, and $$(1-p)\,f$$ are wrong and kept. So the share of wrong answers in the data is:

$$
P(\text{wrong} \mid \text{kept}) = \frac{(1-p)\,f}{p\,t + (1-p)\,f} .
$$

This is Bayes' rule again. Take a judge that looks good, with $$t = 0.95$$ and $$f = 0.05$$, and a question with $$p = 0.3$$. Then the share is $$0.035 / (0.285 + 0.035) = 0.109$$. The judge is wrong on 5 in 100 of the right answers and on 5 in 100 of the wrong ones. Still, 10.9% of the kept answers are wrong.

On a harder question, with $$p = 0.05$$, half of the kept answers are wrong. These rates are our example; the paper does not report how often DeepSeek-V3 misjudges.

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

We ran the sampling and filtering part of stage 3 at toy size on the released DeepSeek-R1-Distill-Qwen-1.5B. It is the smallest model that R1's own 800k samples trained (Part 6), so its answers have R1's shape. We took 10 problems: 5 from the GSM8K test set and 5 from MATH-500, one of each difficulty level, picked with a fixed seed. For each problem we sampled 8 answers with the settings of the paper's own tests: temperature 0.6 and top-p 0.95.

The Transformers library also applies its default top-k of 50, which our call does not switch off. The prompt ends with the line "Please reason step by step, and put your final answer within \boxed{}." Each answer could use at most 2,048 new tokens. The run used a Mac with an Apple GPU (MPS).

```python
with torch.no_grad():
    out = model.generate(ids, do_sample=True, temperature=TEMP, top_p=TOP_P, max_new_tokens=MAX_NEW,
                         num_return_sequences=N_SAMPLES, pad_token_id=tok.eos_token_id)
```

First, keep only the correct answers. **Method 1** is our own check: find the last `\boxed{...}`, match its braces by hand, clean both answers with `norm`, and compare.

```python
import re


def norm(s):
    """Make two ways of writing one answer look the same: no spaces, no \\left/\\right, \\dfrac -> \\frac, ..."""
    s = s.strip().strip('$').rstrip('.')
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)                     # 1,000 -> 1000, but the pair -2,1 keeps its comma
    for a, b in [('\\left', ''), ('\\right', ''), ('\\dfrac', '\\frac'), ('\\tfrac', '\\frac'), ('\\!', ''),
                 ('^\\circ', ''), ('^{\\circ}', ''), ('\\$', ''), (' ', '')]:
        s = s.replace(a, b)
    return s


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

Then the three filters, on the thinking part only. The mixed-language filter reuses the language reward from stage 2. The paper gives no thresholds, so these are ours. A language reward below 0.99 is "mixed", and a paragraph of more than 120 words is "long". Here a word is anything between two spaces, so numbers and signs count too.

```python
import re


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

Our limit of 2,048 tokens is the main filter here. On the four harder MATH-500 problems, not one of the 32 answers closed its thinking in time. The paper lets R1 think for up to 32,768 tokens, so our run cannot say what the model would do with more room.

The last line connects back to the cold start. It looks only at one flag, right or not, and the printed words "all 8 rewards" mean that flag. In 6 of our 10 groups, all eight flags were the same. In two groups all were right. In the other four, all 32 answers were cut off, so they got 0 without a check of their maths.

With that flag as the only reward, every advantage in these six groups is 0. Other rewards, such as the language reward, could still tell the answers apart.

If a base model rarely solves a problem, many of its groups look like this. A cold start may make them less common.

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

{{FIG:p5_funnel|Our rejection-sampling funnel on DeepSeek-R1-Distill-Qwen-1.5B: 80 answers sampled, 42 finished their thinking, 41 were correct, and 39 passed the three readability filters.}}

The two answer checks did not fully agree: they agree on 35 of the 42 finished answers. All seven differences are on one problem:

```text
  methods disagree on math500-L1-362 #0: ours=False math-verify=True pred='\\dfrac{1}{4}' gold='\\frac14'
```

The model wrote `\dfrac{1}{4}` and the reference says `\frac14`. Both mean one quarter. Our string cleaner turns `\dfrac` into `\frac`, so it compares `\frac{1}{4}` with `\frac14`. It does not know that the second is short for the first.

The library math-verify parses both into the number 0.25 and sees they are equal. This is why real pipelines use a parser; the long version names sympy. For answers that rules cannot compare, the paper adds DeepSeek-V3 as a judge.

{{SCENE:ds_r5_sieve|Our 80 real answers as cubes, one column for each of the 10 problems, fall through five sieves. The first sieve holds back 38 answers that did not finish inside 2,048 tokens. The check for right answers holds back 1 more. The three readability sieves hold back 0, 1 and 1. At the bottom are 39 answers, and four problems have none.}}

Look at the columns and not only at the total. We started with 10 problems, and the kept answers come from 6. The four problems with a pass rate of 0 out of 8 are gone, and three of them are the hardest levels of MATH-500. All 32 of their answers hit our token limit. So we cannot separate hard maths from too little room. With more room, some of those 32 answers could have been right.

The readability filters removed only two answers. All 41 correct answers had a language reward of 1.000 by our check, which looks only at the script. These were English maths questions, so this does not tell us how often the model mixes languages elsewhere.

One answer had a paragraph of 122 words, and one had a code block. We expect the paper's filters to remove far more from a raw RL checkpoint like Dev-2, but the paper gives no counts.

The kept answers become a tiny SFT file, one JSON record per line, with the user's turn and the model's turn. One trap: do not pass these records through the chat template of stage 1. That template cuts the thinking out of every finished old answer, so it would delete the very text that we want to teach. Training code must write the full answer itself, with `<think>`, the thinking, `</think>` and the summary. Here is the shortest record (`results/r1_part5_sft.jsonl`). We cut it at the two marks `[...]` and kept the border between thinking and summary:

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
   "content": "<think>\nOkay, so I have this problem about a raspberry bush, and I need to figure out how many raspberries there are in total. Let me read it again: \"A raspberry bush has 6 clusters of 20 fruit each and 67 individual fruit scattered across the bush. [...] So, I'm confident it's 120 + 67 = 187.\n\n**Final Answer**\nThe total number of raspberries is \\boxed{187}.\n</think>\n\nThe raspberry bush has 6 clusters, each containing 20 fruit. [...] Adding these together gives the total number of raspberries:\n\n\\[ 120 + 67 = 187 \\]\n\nThus, the total number of raspberries is \\(\\boxed{187}\\)."
  }
 ]
}
```

Look at its shape. The thinking opens with `<think>`, which the chat template supplies. The model then reads the problem again, works in short paragraphs and writes `</think>` itself. After `</think>` comes a clean summary with the boxed answer. That is the format of stage 1.

DeepSeek ran this same loop at a scale of about 600k kept answers; we kept 39. Our file is for reading only. Its questions come from test sets, so a model trained on it could not be tested on them fairly.

![The terminal output of r1_part5_reject.py: the per-problem scores, the disagreements of the two answer checks, and the funnel](/img/papers/deepseek-r1/p5-reject-run.png)

> [!TAKEAWAYS]
> - Stage 2 adds a language consistency reward: the share of thinking words in the question's language. It is added to the accuracy reward. In a 7B test the code score fell slightly, and the maths score stayed comparable.
> - Take 16 right answers with only one mixed. Its advantage comes close to -3.75 when the language gap is much larger than 0.0004. At a gap of 1 word in 100 it is -3.61.
> - In our code the clip works on each token. With a clip ratio of 10, a token with a positive advantage gets no more push above a ratio of 11. The lower limit never acts. R1's printed equation uses the ratio of the whole answer instead.
> - Stage 3 samples many answers from the RL checkpoint and keeps the correct ones, graded by rules or by DeepSeek-V3 as a judge. Filters remove mixed languages, long paragraphs and code blocks: about 600k samples.
> - If every answer that passes a yes-or-no check is kept, the model's own right answers stay in their old proportions. One kept answer costs $$1/p$$ tries, so questions with a low pass rate are more often missing.
> - Our toy run on the 1.5B distilled model kept 39 of 80 answers, from 6 of 10 problems. Our 2,048-token limit removed most; the three filters removed only two.

**Next:** [the data mix and the last RL stage](r1-data-mix-and-the-last-rl-stage.md#the-data-mix-600k--200k--800k). DeepSeek throws the trained weights away, keeps the data, and starts again.

<!--PAGE
slug: r1-data-mix-and-the-last-rl-stage
title: "The 800k Data Mix and the Last RL Stage"
description: "Why R1 starts again from the base model with 800k samples, how reward models judge general answers, and why they act for only 400 steps."
covers: "§2.3.3, §2.3.4"
-->

The [page before this one](r1-reasoning-rl-and-rejection-sampling.md) ended with a filter that keeps only the good answers of the RL model. Here those answers meet 200k others. A fresh model learns from the mix, and a last RL stage teaches it what people like.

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
> The "hello" rule is a lesson in taste. A model that thinks for 500 tokens before saying hello is slow and silly. So some examples teach a short or empty thinking part. The model learns that thinking length should depend on the question. The aim is a quick answer to an easy question and long reasoning for a hard one.

> [!PAPER] · §2.3.3 · page 11
> [![We fine-tune DeepSeek-V3-Base for two epochs using the above curated dataset of about 800k samples](/img/papers/deepseek-r1/p5-800k.png)](/img/papers/deepseek-r1/p5-800k.png)
>
> **What it says:** "We fine-tune DeepSeek-V3-Base for two epochs using the above curated dataset of about 800k samples."
>
> **What it means:**
>
> 600k reasoning samples plus 200k other samples make about 800k. Two epochs means the model reads every sample twice. The long version says "2-3 epochs" for the two SFT stages (Appendix B.4.2). Note the model name once more: DeepSeek-V3-Base, not Dev-2. The section below explains why.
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

Check the sum, and then ask a better question: what does the model spend its reading on? The five sample counts add up to the total of the table:

$$
395{,}285 + 211{,}129 + 10{,}124 + 10{,}395 + 177{,}812 = 804{,}745 .
$$

The first four hold 626,933 samples, close to the "about 600k" reasoning samples of v1. The last one is close to the 200k. The match is not exact: the table sorts by topic, not by how a sample was made.

Samples are not equal in length, so count tokens too. A domain with $$n_d$$ samples of $$\bar{L}_d$$ tokens on average holds $$n_d \bar{L}_d$$ tokens. Its share of the reading is that number divided by the total:

$$
\text{share}_d = \frac{n_d\, \bar{L}_d}{N\, \bar{L}} , \qquad \text{share}_{\text{general}} = \frac{177{,}812 \times 1{,}419.8}{804{,}745 \times 5{,}355.3} = 0.059 .
$$

$$N$$ is the number of all samples and $$\bar{L}$$ their mean length. The bottom is about 4.31 billion tokens, one pass over the data. So general samples are 22.1% of the samples but only 5.9% of the tokens. The loss of SFT is usually an average over tokens ([Background](background-the-road-to-r1.md)).

{{SCENE:ds_r5_volume|The 804,745 samples as blocks. The width is the number of samples. First all blocks have the same height, and general samples fill 22.1% of the space. Then each block gets the height of its mean length, so its volume is its tokens. Now general samples fill only 5.9%. STEM and logic are one thin block.}}

If every token has equal weight, longer samples add more terms to that average. The table does not say how much of the real loss comes from each domain. The paper does not say how it weights the samples.

### Why stage 3 starts again from V3-Base

{{FIG:p5_restart|The weights of the RL checkpoint Dev-2 stop at stage 2. Dev-2 only writes data. A fresh copy of DeepSeek-V3-Base learns from that data, together with 200k samples from DeepSeek-V3. Checkpoint names are from the long version.}}

This is the most surprising choice in the section. Dev-2 is the best model of this branch so far on AIME. Why not fine-tune Dev-2 on the 800k samples and continue? The paper does not say. Here is our reading, built from facts in the paper.

**The data carries the skill.** The 600k reasoning samples are Dev-2's best answers, checked and cleaned. A model that learns to write such answers can gain much of the skill without Dev-2's weights. [Part 6](part-6-distillation.md) uses the same data to train small Qwen and Llama models with SFT alone. If the data can carry skill into a different model, it can carry it into a fresh copy of the same base.

**The weights may carry side effects.** Dev-2 went through a long RL run on maths, code, science and logic prompts only, and RL can push a model's style in odd directions. Fine-tuning Dev-2 could keep some of that. Starting from the base gives one training run in which reasoning and general skills learn side by side, from data chosen on purpose.

**A clean mix is easier to control.** With one SFT run on 800k known samples, the authors decide the exact mix. They choose how much maths, how much writing, and which answers have no thinking at all. Each fine-tuning stage on top of another can erase earlier skills. One run from the base avoids that chain of stages.

[Table 3 of the long version](part-5-the-r1-pipeline.md#better-than-r1-zero) shows that the fresh start worked. Dev-3 scores 78.1 on AIME, above Dev-2's 74.0, and 62.1 on AlpacaEval 2.0, above Dev-2's 55.8. On MATH-500 it is slightly lower, 95.4 against 95.9.

It does not show that the restart was better than going on from Dev-2 with the same data. The paper reports no such test. So we also cannot say that the odd habits are gone.

## Stage 4: RL for all scenarios {§2.3.4}

{{FIG:p5_pipeline_4|Stage 4 runs RL on a mix of prompts: rules grade the reasoning prompts, and reward models grade the general ones.}}

> [!PAPER] · §2.3.4 · page 11
> [![Section 2.3.4: a secondary reinforcement learning stage to improve helpfulness and harmlessness while refining reasoning; rule-based rewards for math, code and logic; reward models to capture human preferences for general data, building on the DeepSeek-V3 pipeline with a similar distribution of preference pairs and training prompts](/img/papers/deepseek-r1/p5-rl-all.png)](/img/papers/deepseek-r1/p5-rl-all.png)
>
> **What it says:** "a secondary reinforcement learning stage aimed at improving the model's helpfulness and harmlessness while simultaneously refining its reasoning capabilities." Reasoning data uses "rule-based rewards". General data uses "reward models to capture human preferences", with "a similar distribution of preference pairs and training prompts" as DeepSeek-V3.
>
> **What it means:**
>
> Stage 3 taught the model to write like a helpful assistant by copying examples. Stage 4 lets it practise with feedback. There are two kinds of prompts, and each kind gets its own judge.
>
> A maths prompt still gets a rule: is the boxed answer right. A prompt like "write a polite reply to my landlord" has no rule. For it, a reward model gives a score that predicts which answer people would prefer. This is the first time in the whole paper that a neural reward model drives RL. Section 2.2.2 avoided it for R1-Zero because of reward hacking, and that risk is why it comes only now, at the very end.

### What a preference reward model is

A preference reward model is a language model with one extra output: a single number, the score of an answer. The usual way to train it is on pairs. People (or a strong model) see two answers to one prompt and pick the better one.

The classic training rule is the Bradley-Terry model from 1952. The chance that answer A beats answer B is $$\sigma(r_A - r_B)$$. Here $$\sigma$$ is the sigmoid, $$\sigma(z) = 1/(1 + e^{-z})$$, and $$r_A, r_B$$ are the two scores. A tiny example: if A scores 2 and B scores 1, the gap is 1 and $$\sigma(1) = 0.73$$. So, if this model holds, A should win about 73 times in 100. DeepSeek does not say which formula it used.

The page on RLHF [derives this rule and its loss](r1-rlhf-and-ppo.md#from-a-ranking-to-a-loss), $$-\log \sigma(r_A - r_B)$$ for a pair where A won.

What does the loss feel like in numbers? With the gap of 1, the loss is $$-\log 0.731 = 0.313$$. With no gap it is $$\log 2 = 0.693$$. If the model scored the loser 1 point higher, the loss is 1.313. So training pushes the two scores apart, in the order that the judge gave.

{{FIG:rk5_scale|In short: answer A has the score 2 and answer B has the score 1. The gap is 1, and the sigmoid turns it into a chance: A is preferred 73 times in 100 and B 27 times.}}

> [!DEFINITION] Preference reward model
> In the common form, a model that reads a prompt and an answer and outputs one number. It is trained so that preferred answers get higher numbers than rejected ones. The Bradley-Terry rule is $$P(A \succ B) = \sigma(r_A - r_B)$$. A score gap of 0 means a coin flip; a large gap means near certainty.

> [!PAPER] · §2.3.4 · page 11
> [![Helpfulness focuses exclusively on the final summary, minimizing interference with the underlying reasoning process; harmlessness evaluates the entire response of the model, including both the reasoning process and the summary](/img/papers/deepseek-r1/p5-helpful-harmless.png)](/img/papers/deepseek-r1/p5-helpful-harmless.png)
>
> **What it says:** "For helpfulness, we focus exclusively on the final summary", "minimizing interference with the underlying reasoning process." "For harmlessness, we evaluate the entire response of the model, including both the reasoning process and the summary".
>
> **What it means:**
>
> A general prompt belongs to one of two data sets, helpfulness or safety, by the long version (§3.1). So one answer gets one of the two judges, and each judge reads a different part.
>
> The helpfulness judge reads only the summary. If it also read the thinking, it might reward thinking that looks polished, and RL would push the reasoning toward style over substance.
>
> Keeping the thinking out of view means the judge never scores the reasoning style directly. It does not cut every link. The reward still flows back to all the tokens of the answer, thinking included. And the summary depends on the thinking before it. The paper's own word is "minimizing" the interference, not removing it.
>
> On a safety prompt, the harmlessness judge reads everything. Harmful content in the thinking is still harmful, because a user can see the thinking. A dangerous plan does not become safe because the summary refuses. So safety checks the whole text.
>
> This matches the chat template we read in stage 1. The summary is the part for people, the part of a finished answer kept in the chat history, and the part the helpfulness judge scores.
>
> The thinking is the model's workspace. For general prompts, no preference score judges its style. But the language reward still reads it, and the format reward checks its tags.

{{FIG:sk5_zoom|In short: an answer is a long thinking part and a short summary. On a safety prompt, the harmlessness judge reads all of it. On a helpfulness prompt, the other judge reads only the summary, so it never scores the style of the thinking.}}

The long version tells how these reward models were built. The details below are from that version.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · §3.1 · page 7
> [![The helpful and safety reward models of the long version: preference pairs judged by querying DeepSeek-V3 four times with random A and B positions to mitigate positional bias, 66,000 data pairs, a reward head on the DeepSeek-R1 architecture; the safety reward model uses 106,000 prompts with responses labelled safe or unsafe and a point-wise method](/img/papers/deepseek-r1/p5-long-rm.png)](/img/papers/deepseek-r1/p5-long-rm.png)
>
> **What it says:** For each pair, "we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias." They "curated 66,000 data pairs". The model has "a reward head". The safety model uses "106,000 prompts with model-generated responses", each response labelled safe or unsafe, and a "point-wise" method.
>
> **What it means:**
>
> The helpfulness labels came from DeepSeek-V3 as a judge, not from people. A judge model tends to prefer whichever answer it sees first. Asking four times with a random order, and averaging, makes that smaller; we compute how much below. They also kept only pairs with a clear winner: a score difference above 1. Chosen and rejected answers have about the same length, which gives the reward model less reason to learn "longer is better".
>
> The two models learn in two ways. Helpfulness uses a "pairwise loss": which of two answers is better. The paper does not print that loss; the Bradley-Terry loss above is the usual one. Its Equation 5 writes this reward as a function of two answers, where our example scores each answer alone. Safety is point-wise: is this one answer safe or not, by written rules. The label belongs to the answer, not to the question: one question can get a safe and an unsafe answer.

How much does the shuffling help? Here is a small model of it, ours and not the paper's. Let $$\Delta$$ be the true difference between the two answers. The judge adds a bonus $$b$$ to the answer that it sees first. In query $$j$$, the sign $$s_j$$ is $$+1$$ if the better answer came first and $$-1$$ if it came second. The measured difference is the average over the four queries:

$$
\hat{\Delta} = \Delta + \frac{b}{4}\sum_{j=1}^{4} s_j, \qquad \mathbb{E}[\hat{\Delta}] = \Delta, \qquad \operatorname{sd}[\hat{\Delta}] = \frac{b}{\sqrt{4}} = \frac{b}{2} .
$$

The average of one $$s_j$$ is 0, so the bonus adds nothing on average. But one pair is judged only four times. Each $$s_j$$ has the variance 1, so the mean of four has the variance 1/4, and the typical error left over is $$b/2$$.

The two orders are perfectly balanced only if exactly two of the four are $$+1$$. That happens in 6 of the 16 cases, 0.375. So before any filter, the bias is gone on average over many pairs. But DeepSeek keeps only the pairs with a measured gap above 1, and that choice favours pairs where the bonus helped. For one pair, the typical error left over is half of what a single query would leave. A fixed plan, two times each way, would remove this kind of error completely.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · §3.2.2 · page 8
> [![The second RL stage of the long version: the reward is the sum of a reasoning reward, a general reward and a language reward; the reasoning reward is the rule reward; the general reward is the reward model score plus the format reward; a reduced temperature of 0.7; 1,700 training steps, with general instruction data and preference rewards only in the final 400 steps, because more steps with the model-based reward may lead to reward hacking](/img/papers/deepseek-r1/p5-long-rl2.png)](/img/papers/deepseek-r1/p5-long-rl2.png)
>
> **What it says:** $$\text{Reward} = \text{Reward}_{\text{reasoning}} + \text{Reward}_{\text{general}} + \text{Reward}_{\text{language}}$$. The stage uses "a reduced temperature of 0.7" and has "1,700 training steps", with preference rewards used "exclusively in the final 400 steps", because more steps "may lead to reward hacking".
>
> **What it means:**
>
> The reward is again a plain sum, now of three parts. A reasoning prompt gets the rule reward. A general prompt gets the reward model's score plus a format reward. Every answer also gets the language reward of stage 2.
>
> The schedule shows how much the authors fear reward hacking. The reward models act for only the last 400 of 1,700 steps. The long version's appendix shows why: with longer training on the helpfulness reward model, the reward kept rising while the Codeforces score fell. The model was learning to please the judge. So the authors keep the dose short and late.

The long version prints the whole reward in three lines, Equations 8 to 10:

$$
\begin{aligned}
\text{Reward} &= \text{Reward}_{\text{reasoning}} + \text{Reward}_{\text{general}} + \text{Reward}_{\text{language}} \\
\text{Reward}_{\text{reasoning}} &= \text{Reward}_{\text{rule}} \\
\text{Reward}_{\text{general}} &= \text{Reward}_{\text{reward\_model}} + \text{Reward}_{\text{format}}
\end{aligned}
$$

$$\text{Reward}_{\text{rule}}$$ is the check by a program. Equation 4 of the long version defines it as accuracy plus format. $$\text{Reward}_{\text{reward\_model}}$$ is the score of the helpfulness or the safety model, whichever data set the prompt came from. $$\text{Reward}_{\text{format}}$$ checks the tags, and the language reward is the share from stage 2. This is a definition, so there is nothing to derive.

We read it like this: one prompt is either a reasoning prompt or a general one, so the other term is 0. Give one point for the format. A maths answer that is right, in the right format and 0.9 in the right language gets $$(1 + 1) + 0 + 0.9 = 2.9$$. A polite letter with the judge's score 1.2, the format point 1 and one language gets $$0 + (1.2 + 1) + 1 = 3.2$$. The scores in this example are made up.

The two numbers are never compared with each other. GRPO compares only the 16 answers to the same prompt, and all of them have the same kind of reward. So a maths prompt and a letter need no common scale.

Inside one prompt the scales do matter. Say two letters both get the format point. Their judge scores are 1.2 and 0.5, and their language rewards are 0 and 1. The sums are 2.2 and 2.5, so the second wins. With a judge that gives numbers twice as large, the sums are 3.4 and 3.0, and the first wins. A sum without weights still has weights: the sizes of its parts.

Two more numbers show the danger. In the long version's Figure 6, the mean reward rises from 3.53 (first ten points) to 4.35 (last ten points). Over the same run, the Codeforces pass@1 is 0.335 at step 50, at most 0.346 at step 350, and 0.289 at step 700. We read both curves from the coordinates in the PDF. So the judge's score went up by almost a quarter while the coding score lost about a sixth of its best value.

Now compare the schedule: 400 steps of 1,700 are 23.5% of the stage. In Figure 6 the coding curve has its highest point at step 350. But that is a separate, longer experiment, and the paper does not say that its steps match these 400. It also reports no test of other cut-off points.

{{FIG:rk5_steps|In short: the last RL stage has 1,700 steps. For 1,300 steps only rules give the reward. The reward models and the general prompts join for the last 400 steps, 23.5% of the stage, because a longer time could lead to reward hacking.}}

What did the last stage buy? The long version's [Table 3](part-5-the-r1-pipeline.md#better-than-r1-zero) shows it. From Dev-3 to R1, AIME moves only from 78.1 to 79.8, but AlpacaEval 2.0 goes from 62.1 to 87.6 and ArenaHard from 75.6 to 92.3. Reasoning was mostly done by stage 3. Stage 4 made R1 pleasant to talk to.

> [!TAKEAWAYS]
> - About 200k non-reasoning samples come from the DeepSeek-V3 pipeline. Simple queries like "hello" get no chain of thought. In the long version the whole mix is 804,745 samples.
> - General samples are 22.1% of the data but only 5.9% of its tokens. Long reasoning is most of what the model reads.
> - Stage 3 restarts from DeepSeek-V3-Base, not from the RL checkpoint. The data can carry much of the skill; the same 800k later trains the distilled models. The paper does not compare this with going on from Dev-2.
> - Stage 4 uses rule rewards for reasoning and reward models for general prompts. A helpfulness prompt is judged on the summary only, a safety prompt on the whole response.
> - In the Bradley-Terry model, a gap between two scores gives a chance to win: a gap of 1 means 73 times in 100. DeepSeek does not print its formula.
> - The reward models act for only the last 400 of 1,700 steps. In a longer test run, the reward kept rising while the coding score fell.

**Next:** [Part 6, distillation](part-6-distillation.md). The same 800k samples teach six small models to reason.

## The paper and the code

[Paper, v1 of January 2025](https://arxiv.org/abs/2501.12948v1) · [Long version, v2](https://arxiv.org/abs/2501.12948v2) · [Official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [Our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)
