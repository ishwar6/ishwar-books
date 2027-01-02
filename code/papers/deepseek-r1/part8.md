---
title: "GRPO from Scratch on a Pretrained Model: the Prompt, the Rewards, the Samples"
description: "The first half of R1-Zero's recipe as Python: the prompt template, two rule-based rewards, and a sampler that measures every token it wrote."
part: 8
covers: "§2.2, §2.2.2, §2.2.3, Table 1"
date: 2026-11-21
tags: [deepseek, grpo, reinforcement-learning, from-scratch, pytorch, trl]
---

Parts 2 and 3 took R1-Zero's recipe apart, one equation and one rule at a time. Here we put it back together in about 330 lines of Python. The code takes a pretrained model, asks it maths questions, and trains it with only two rule checks. Is the final answer right? Is it in the requested shape?

We wrote the method from scratch, not the model. In our runs, both models learned the shape. One gave more right answers after training, and the other gave fewer.

The work fills three pages. This one goes from a question to eight scored answers. [The next one](r1-grpo-as-code.md) turns the scores into a loss, and tests that loss against its equations and against TRL, a widely used library. [The third](r1-the-laptop-run.md) trains a small model on a laptop and reports what happened, including what did not.

{{FIG:rk8_path|The path of these three pages. You are on the first: from a question to eight answers with a score.}}

## The recipe in one paragraph {§2.2}

> [!PAPER] · §2.2 · page 5
> [![Section 2.2 of the paper: the authors explore the potential of LLMs to develop reasoning capabilities without any supervised data, focusing on their self-evolution through a pure reinforcement learning process](/img/papers/deepseek-r1/p8-pure-rl.png)](/img/papers/deepseek-r1/p8-pure-rl.png)
>
> **What it says:** "we explore the potential of LLMs to develop reasoning capabilities without any supervised data, focusing on their self-evolution through a pure reinforcement learning process."
>
> **What it means:**
>
> During this training, no one shows R1-Zero a worked solution as a target to copy. (Its base model had read much text before, and that text can hold solutions.) It gets a question and writes an answer. Then it learns only from two checks: was the final answer right, and was it in the requested shape?
>
> Over thousands of rounds, answers that ended well become more likely and answers that ended badly become less likely.
>
> That loop has four parts, and each part is one file of our package. A template turns a question into a prompt. A sampler writes several answers. Two rules score them. GRPO, the update rule of [Part 2](part-2-grpo.md), turns the scores into a change of the weights. Everything else is bookkeeping.

The package lives in [code/papers/deepseek-r1/minir1](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1/minir1). It uses PyTorch and the `transformers` library to load the model and to sample text. Every step of the method itself is our own code.

{{FIG:p8_map|The minir1 package as one loop. A question goes through the template, the sampler writes G answers, the rules score them, GRPO turns the scores into a loss, and train.py repeats this. eval.py measures held-out questions before and after.}}

| File | Lines | What it holds | Paper |
|---|---|---|---|
| `template.py` | 22 | The prompt of Table 1 | §2.2.3 |
| `rewards.py` | 81 | The accuracy rule and the format rule | §2.2.2 |
| `grpo.py` | 87 | Sampling, log-probabilities, Eq. 3, Eq. 1 and Eq. 2 | §2.2.1 |
| `train.py` | 109 | The data, the loop and the log | §2.2 |
| `eval.py` | 28 | Held-out questions, scored with the same rules | §2.2.4 |

The three pages walk through the files in the order a question meets them. For each piece you see the lines of the paper, the code, and a check.

## The template {§2.2.3}

{{FIG:p8_map_template|You are here: template.py turns a question into the text the model reads.}}

> [!PAPER] · Table 1 · page 6
> [![Table 1 of the paper, the template for DeepSeek-R1-Zero: a conversation between User and Assistant, the reasoning process and answer enclosed within think and answer tags, then User: prompt. Assistant:](/img/papers/deepseek-r1/p8-table1.png)](/img/papers/deepseek-r1/p8-table1.png)
>
> **What it says:** "The reasoning process and answer are enclosed within `<think> </think>` and `<answer> </answer>` tags, respectively", ending with "User: prompt. Assistant:".
>
> **What it means:**
>
> This one paragraph is the whole instruction. The model reads it, then the question, then "Assistant:", and it continues the text. A base model was trained only to continue text, so the template frames the question as a conversation that it can continue.
>
> The two tag pairs are what the rules check later. The thinking goes between the think tags, and the final answer between the answer tags. [Part 3](part-3-rewards-and-the-template.md#training-template) explains the template in full.

> [!PAPER] · §2.2.3 · page 6
> [![Section 2.2.3: the authors intentionally limit their constraints to this structural format, to accurately observe the model's natural progression during the RL process](/img/papers/deepseek-r1/p8-limit.png)](/img/papers/deepseek-r1/p8-limit.png)
>
> **What it says:** "We intentionally limit our constraints to this structural format", so that they can "accurately observe the model's natural progression during the RL process."
>
> **What it means:**
>
> The template says where the thinking goes, not how to think. It does not ask the model to check its work or to try another method. So the prompt does not ask for any such habit that appears later. The reward may have taught it, or the base model may have had it from the start. Only a comparison with the untrained model can tell, and [Liu et al. (2025)](https://arxiv.org/abs/2503.20783) saw self-checks in base models before any RL.
>
> We keep this rule. Our code changes the content of the template in no way.

Here is the whole file:

```python
"""Table 1 of the paper: the only instruction DeepSeek-R1-Zero gets. It fixes the shape of the answer
(<think> ... </think> <answer> ... </answer>) and says nothing about how to reason."""

TEMPLATE = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. "
    "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. "
    "The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, "
    "respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. "
    "User: {prompt}. Assistant:"
)
# Our one addition: the prompt ends with the opening tag, so a 0.5B model starts inside <think> (see the text).
PREFILL = ' <think>'


def make_prompt(question):
    """Put one question into the template. The text is fed to the model as is: no chat template, no examples."""
    return TEMPLATE.format(prompt=question.strip().rstrip('.')) + PREFILL


def full_completion(generated):
    """What the rewards see: the prefilled tag plus the generated text."""
    return '<think>' + generated
```

The constant is Table 1 word for word. We made one addition, and the code says so: the prompt ends with the opening tag ` <think>`. The model then starts inside the thinking block.

> [!DEFINITION] Prefill
> Text that we put at the start of the model's answer before it writes anything. The model continues from there. Here the prefill is the opening tag ` <think>`, so every answer starts in the thinking block.

Why the prefill? Without it, our 0.5B models rarely passed the format check. Our questions come from GSM8K, a set of school word problems whose answers are whole numbers, a few of them negative. We sampled 4 answers to each of 24 training questions, at temperature 1, with at most 300 new tokens:

```text
Qwen/Qwen2.5-0.5B: 96 samples, accuracy reward 0.010, format reward 0.021, mean length 198 tokens, 45 s
Qwen/Qwen2.5-0.5B-Instruct: 96 samples, accuracy reward 0.031, format reward 0.000, mean length 215 tokens, 44 s
```

With the plain template, the base model passed the format check on 2 of 96 answers (0.021) and the instruction-tuned model on none. With the prefill, both start to pass it:

```text
Qwen/Qwen2.5-0.5B: 96 samples, accuracy reward 0.021, format reward 0.115, mean length 137 tokens, 45 s
Qwen/Qwen2.5-0.5B-Instruct: 96 samples, accuracy reward 0.052, format reward 0.427, mean length 141 tokens, 43 s
```

The base model now passes on 11 of 96 answers (0.115) and the Instruct model on 41 of 96 (0.427). Why does that matter so much? GRPO's reward signal comes only from differences inside a group. If every answer in a group gets the same reward, the rewards push nothing up or down ([the next page](part-8-train-a-reasoner-from-scratch.md#step-3-the-group-advantage-eq-3) shows why). So count how often that happens for the format reward.

### How often is a whole group equal?

Say one answer passes the check with probability $$p$$, and the $$G$$ answers of a group do not depend on each other. The chance that two independent things both happen is the product of their chances. So all $$G$$ answers pass with probability $$p \times p \times \dots = p^G$$. One answer fails with probability $$1-p$$, so all fail with probability $$(1-p)^G$$. A group cannot do both, so the two chances add up:

$$
P_{\text{equal}} = p^G + (1-p)^G
$$

$$P_{\text{equal}}$$ is the chance that the whole group gets the same format reward. This is our own small calculation, not an equation of the paper. By hand with $$p = 0.5$$ and $$G = 2$$: $$0.25 + 0.25 = 0.5$$. Two coins show the same side half of the time.

Now our group size, $$G = 8$$, and the measured starts:

| Start | $$p$$ | All 8 equal |
|---|---|---|
| base model, plain template | 2 of 96 | 84% |
| base model, prefill | 11 of 96 | 38% |
| Instruct model, prefill | 41 of 96 | 1% |

With the plain template, about 84 of 100 groups would teach nothing about the format. The prefill cuts that to 38 for the base model and to about 1 for the Instruct model. Real groups are equal more often than this, because $$p$$ differs from question to question: an easy question passes often, a hard one rarely.

This counts one reward with two values. The full reward of the next section can be 0, 1 or 2, so three chances add up: $$p_0^G + p_1^G + p_2^G$$. Here $$p_j$$ is the chance of a total of $$j$$ points. With the chances 0.25, 0.5 and 0.25 and $$G = 8$$, that is 0.4%.

{{FIG:rk8_groups|In short: a group teaches only when its answers differ. On the left, all eight answers fail the format check, so this check pushes nothing. On the right, three pass and five fail, so there is something to compare.}}

The prefill does not tell the model how to reason, so it keeps the spirit of §2.2.3. The rewards still see the full text: `full_completion` puts the tag back in front of what the model wrote.

## The rewards {§2.2.2}

{{FIG:p8_map_rewards|You are here: rewards.py turns each answer into a number.}}

> [!PAPER] · §2.2.2 · page 6
> [![Section 2.2.2, accuracy rewards: the accuracy reward model evaluates whether the response is correct; for math problems the model must provide the final answer in a specified format, enabling reliable rule-based verification of correctness](/img/papers/deepseek-r1/p8-accuracy.png)](/img/papers/deepseek-r1/p8-accuracy.png)
>
> **What it says:** "The accuracy reward model evaluates whether the response is correct." The model must "provide the final answer in a specified format", which enables "rule-based verification of correctness."
>
> **What it means:**
>
> Many maths questions have one fixed answer, so a program can check it. (A proof can take many right forms, so comparing one result is not enough there.) The trick is to know where the answer is. A free text answer can hold ten numbers, and the last one is not always the result.
>
> So the paper asks for the answer in a fixed place, for example inside a box. Our place is the answer tags. The rule reads the text between them and compares it with the known answer. No model judges anything.

> [!PAPER] · §2.2.2 · page 6
> [![Section 2.2.2, format rewards: a format reward model enforces the model to put its thinking process between think and close think tags](/img/papers/deepseek-r1/p8-format.png)](/img/papers/deepseek-r1/p8-format.png)
>
> **What it says:** a format reward "enforces the model to put its thinking process between '`<think>`' and '`</think>`' tags."
>
> **What it means:**
>
> The second rule ignores whether the answer is right. It checks only the shape of the text. The paper names only the think tags here, and its template also asks for the answer tags. Our rule is stricter than that sentence: it checks both pairs, their order, that they hold text, and that nothing stands around them.
>
> The format rule is the easier one to earn, so it is often learned first. It also makes the accuracy rule usable, because the accuracy rule needs the answer tags to find the answer.

> [!PAPER] · §2.2.2 · page 6
> [![Section 2.2.2: the authors do not apply the outcome or process neural reward model, because the neural reward model may suffer from reward hacking in large-scale reinforcement learning](/img/papers/deepseek-r1/p8-no-neural.png)](/img/papers/deepseek-r1/p8-no-neural.png)
>
> **What it says:** "We do not apply the outcome or process neural reward model", because "the neural reward model may suffer from reward hacking".
>
> **What it means:**
>
> A neural reward model is a network that guesses how good an answer is. A policy that trains against an imperfect one can find answers that score well but are poor. That is reward hacking. A rule has no learned guess to fool, but it can still have holes. A careless number parser can pay for a wrong answer, and a loose format check can pay for an empty block. [Part 3](part-3-rewards-and-the-template.md) shows such holes, and our first version of this package had some of them (see below).
>
> This choice also keeps our package small. The whole reward is a short file of plain Python.

> [!DEFINITION] Regular expression
> A small pattern language for text. `<answer>(.*?)</answer>` means "the opening tag, then the shortest run of any characters, then the closing tag". Python's `re` module finds every place where the pattern fits.

Here is the whole file:

```python
"""The two rule-based rewards of §2.2.2. No neural reward model: a few lines of Python decide each reward."""
import re
from fractions import Fraction

ANSWER_RE = re.compile(r'<answer>(.*?)</answer>', re.DOTALL)
TAG_RE = re.compile(r'</?(think|answer)>')
# One number: '-3', '12.5', '1/2', '-7/4', '1e3'. The lookarounds stop it from starting or ending inside a word.
NUMBER_RE = re.compile(r'(?<![\w.])(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?(?!\w|\.\d)')
OPERATOR_RE = re.compile(r'\d\s*(?:[-+*×÷^])\s*\(?-?\d')     # '10 - 2', '3 * 4', '2^3': an expression, not a number


def extract_answer(completion):
    """The text inside the last <answer> ... </answer> pair, or None when there is no such pair."""
    found = ANSWER_RE.findall(completion)
    return found[-1].strip() if found else None


def extract_boxed(text):
    """What is inside the last \\boxed{...}, counting braces so that '\\boxed{\\frac{1}{2}}' works. None if unclosed.
    The brace must come right after \\boxed: '\\boxed words {18}' is not a box."""
    boxes = list(re.finditer(r'\\boxed\s*\{', text))
    if not boxes:
        return None
    i, depth = boxes[-1].end() - 1, 0                    # i is the opening brace of the last box
    for j in range(i, len(text)):
        depth += {'{': 1, '}': -1}.get(text[j], 0)
        if depth == 0:                                   # the brace that closes the box
            return text[i + 1:j]
    return None


def to_number(text):
    """The final value of an answer as an exact Fraction, or None when it is not one number.
    '$1,250.00' -> 1250, 'x = -3' -> -3, '3 + 4 = 7' -> 7, '1/2' -> 1/2, '\\boxed{36/2}' -> 18, '1e3' -> 1000,
    '10 - 2' -> None (an unworked expression), '2^3' -> None, 'none' -> None."""
    if '\\boxed' in text:
        text = extract_boxed(text)                       # the box is the final answer
        if text is None:
            return None
    text = text.split('=')[-1]                           # the final expression: what comes after the last '='
    text = re.sub(r'\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}', r'\1/\2', text)     # \frac{a}{b} -> a/b
    text = re.sub(r'\\text\{[^{}]*\}|\\[$%,!]|[$%]', ' ', text)               # unit text, dollar and per cent signs
    while re.search(r'\d,\d{3}(?!\d)', text):
        text = re.sub(r'(\d),(\d{3})(?!\d)', r'\1\2', text)                    # 1,250,000 -> 1250000
    if OPERATOR_RE.search(text):
        return None                                      # a sum or a power left unworked: no single number
    found = NUMBER_RE.findall(text)
    if not found:
        return None
    a, b = found[-1]                                     # the last number of the final expression
    value = Fraction(float(a)) if 'e' in a.lower() else Fraction(a)
    return None if b and float(b) == 0 else (value / Fraction(b) if b else value)


def accuracy_reward(completion, gold):
    """1.0 when the number in the <answer> tags equals the known answer, else 0.0 (the 'accuracy reward')."""
    answer = extract_answer(completion)
    if answer is None:
        return 0.0                                   # no answer tags: nothing to check
    value = to_number(answer)
    return float(value is not None and value == Fraction(gold))


def format_reward(completion):
    """1.0 when the completion is exactly <think> ... </think> <answer> ... </answer>: each tag once, in this order,
    both blocks non-empty, nothing before, between or after them (the 'format reward'). Part 3's tag parser."""
    tags = list(TAG_RE.finditer(completion))
    if [t.group(0) for t in tags] != ['<think>', '</think>', '<answer>', '</answer>']:
        return 0.0                                   # a tag is missing, repeated or out of order
    t1, t2, a1, a2 = tags
    if completion[:t1.start()].strip() or completion[t2.end():a1.start()].strip() or completion[a2.end():].strip():
        return 0.0                                   # text before, between or after the two blocks
    if not completion[t1.end():t2.start()].strip() or not completion[a1.end():a2.start()].strip():
        return 0.0                                   # an empty block
    return 1.0


def total_reward(completion, gold):
    """The reward GRPO sees. Version 1 of the paper names the two rules but not how they combine; the later version
    adds them with the same weight (its Eq. 4). So one answer earns 0, 1 or 2."""
    return accuracy_reward(completion, gold) + format_reward(completion)
```

`extract_answer` takes the last answer pair. In our runs there is normally only one, because the sampler stops at the first `</answer>`. A change of mind must come before that tag.

`to_number` reads the final value of the answer. If there is a `\boxed{...}`, it takes what is inside the last box, counting braces. It keeps only what comes after the last `=`, so "3 + 4 = 7" gives 7. It removes dollar signs and the commas of thousands, so a dollar price of 1,250.00 written with its sign gives 1250. A fraction counts as a fraction and `1e3` as a thousand.

The parser rejects some sums and powers that were never worked out, such as "10 - 2" and `2^3`. They give no number, and so no accuracy point. In the right shape they still earn the format point. Other spellings can still fool it, as the second note below shows.

`format_reward` is the tag parser of [Part 3](part-3-rewards-and-the-template.md). It finds the four tags and asks for exactly `<think>`, `</think>`, `<answer>`, `</answer>`, once each and in this order. Both blocks must hold some text, and nothing may stand before, between or after them.

> [!NOTE] Our first version had two holes
> The first version of this file used the last number of the answer, and one regular expression for the format. Both paid for things they should not.
>
> `1/2` earned the accuracy point against a gold answer of 2, because the last number in "1/2" is 2. `1e3` earned it against a gold answer of 3. And `<think> </think><answer> </answer>` earned the format point with two empty blocks, as did an answer with two think blocks. Saved training answers had such shapes and got the point. The run in these pages uses the fixed rules.

Here are the fixed rules on those hand-made cases:

```text
accuracy, answer             '18' gold   18: value    18  reward 1
accuracy, answer      '$1,250.00' gold 1250: value  1250  reward 1
accuracy, answer      '3 + 4 = 7' gold    7: value     7  reward 1
accuracy, answer            '1/2' gold    2: value   1/2  reward 0
accuracy, answer            '1e3' gold    3: value  1000  reward 0
accuracy, answer  '\\boxed{36/2}' gold   18: value    18  reward 1
accuracy, answer         '10 - 2' gold    8: value  None  reward 0
accuracy, answer            '2^3' gold    8: value  None  reward 0
format 1: '<think> 2 + 3 = 5 </think> <answer> 5 </answer>'
format 0: '<think> </think><answer> </answer>'
format 0: '<think> a </think><think> b </think><answer> 5 </answer>'
format 0: '<think> a </think><answer> 5 </answer> more'
format 0: '<think> a <answer> 5 </answer>'
```

> [!NOTE] The fixed number rule still has holes
> A later review found more. `to_number` still takes the last number when the text holds several, so "20 or 18" and "2 x 18" both give 18. It misses some unworked sums and powers: "2 + ( 8 )" gives 8, and `2^{3}` gives 3. It also loses some signs: "18%" gives 18, and so does -18 written with the long Unicode minus.
>
> Scientific notation goes through a float, so `1e-1` is not exactly 1/10, and `1e999` raises an error. `Fraction(a)` alone would read `1e-1` exactly.
>
> We left these holes in the code, because the saved runs used it. We did close one after the runs: `\boxed words {18}` once counted as a box with 18 in it. Now the brace must come right after `\boxed`. None of the answers whose text we kept contains `\boxed`, so their rewards stay the same. We kept the text of 160 of the 800 test answers, so we cannot check the rest again.
>
> On the 400 held-out answers of each run, our rule and the math_verify procedure below gave the same score every time. The library itself ran only where an answer had a complete pair of answer tags. We did not save all training answers, so we cannot say how often a hole paid there.

Version 1 of the paper names the two rewards but does not say how they combine. The later, longer version adds them with the same weight (its Eq. 4). We do the same:

$$
r_i = r_i^{\text{acc}} + r_i^{\text{format}}
$$

$$r_i$$ is the reward of answer $$i$$. $$r_i^{\text{acc}}$$ is 1 if the number is right, else 0. $$r_i^{\text{format}}$$ is 1 if the shape is right, else 0. So one answer earns 0, 1 or 2. The code is the last line of the file, `accuracy_reward(...) + format_reward(...)`.

The equal weights are a choice, not a result. They have a side effect that the third page meets: a tidy wrong answer earns 1 point, half of the maximum. A model that rarely gets the number right can still collect that point.

**Method 2, with libraries.** The math_verify library parses two maths expressions and checks if they are equal. It reads fractions and much of LaTeX. It can drop a unit without checking it: our version accepts "10 cm" when the answer is "10 m".

We scored every answer of the held-out evaluation in two ways: with our accuracy rule, and with math_verify. Both read the text inside the last answer tags and compare it with the GSM8K answer. For the format rule we wrote a second, independent check. It is one regular expression: neither block may contain a tag, and each block must hold a non-space character.

```text
before: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
before: our format parser and an independent regular expression agree on 200 of 200 answers
after: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
after: our format parser and an independent regular expression agree on 200 of 200 answers
```

Both checks agree on all 400 answers of the Instruct run (200 before training, 200 after). They also agree on the 400 answers of the base run.

A few of these agreements are automatic. Without a complete pair of answer tags, math_verify does not run, and both sides give 0. Among the 160 answers with saved text, that is the case for 7. Five have neither tag, one has only the opening tag and one only the closing tag.

Read these numbers for what they are. The math_verify check covers only the accuracy rule, and both sides read the same text: what `extract_answer` found inside the last answer tags. It does not test the extraction itself, and it says nothing about format. The format check is the separate second line. GSM8K answers are also whole numbers, a few of them negative, which keeps the comparison easy: the fraction and power cases above barely occur here. For MATH or AIME problems, use math_verify, or a parser like it, as the accuracy rule.

## Group Relative Policy Optimization {§2.2.1}

Now the heart of the method. GRPO comes from an earlier DeepSeek paper on maths, and [Part 2](part-2-grpo.md) explains each equation term by term. Here and on the next page we write each equation as a short function.

> [!PAPER] · §2.2.1 · page 5
> [![Section 2.2.1: GRPO foregoes the critic model that is typically the same size as the policy model, and estimates the baseline from group scores instead; for each question it samples a group of outputs from the old policy](/img/papers/deepseek-r1/p8-grpo-intro.png)](/img/papers/deepseek-r1/p8-grpo-intro.png)
>
> **What it says:** GRPO "foregoes the critic model" and "estimates the baseline from group scores instead". For each question it "samples a group of outputs" from the old policy.
>
> **What it means:**
>
> To learn, the model must know whether an answer was better or worse than expected. PPO, the usual method, learns a critic that predicts what to expect. For language models that is often a second network of about the same size, though PPO can also share one network. GRPO drops the critic. It asks the same question G times and uses the group's own average as the expectation.
>
> Think of a teacher who grades on a curve. Your score counts only against the scores of your classmates on the same test. A hard test lowers everyone's score, but the best answers still stand out.

### Step 1: sample a group

Four letters name the sizes of the tables in the code. $$B$$ is the number of answers in the batch, and $$P$$ is the length of the longest prompt. $$T$$ is the length of the longest answer, and $$V$$ is the number of scores at each position. Qwen's tokenizer has only 151,665 entries; the other scores are padding.

In the check on the next page, 2 questions with 4 answers each give $$B = 8$$ and $$T = 96$$. Qwen has $$V = 151{,}936$$, so the scores there form a table of $$8 \times 96 \times 151{,}936$$ numbers.

{{FIG:p8_map_grpo_sample|You are here: sample_group writes G answers to each question with the current model.}}

> [!DEFINITION] Policy
> In reinforcement learning, the policy is the thing that chooses actions. Here the policy is the language model: each token it writes is an action. $$\pi_\theta(o \mid q)$$ is the probability that the model with weights $$\theta$$ writes the answer $$o$$ to the question $$q$$.

```python
@torch.no_grad()
def sample_group(model, tok, prompts, G, max_new_tokens, temperature=1.0):
    """Sample G completions for each prompt from the current policy (the 'old policy' of Eq. 1)."""
    texts = [p for p in prompts for _ in range(G)]               # B = len(prompts) * G, groups side by side
    enc = tok(texts, return_tensors='pt', padding=True, padding_side='left').to(model.device)
    out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                         repetition_penalty=1.0, max_new_tokens=max_new_tokens,
                         stop_strings=['</answer>'], tokenizer=tok, pad_token_id=tok.pad_token_id)
    prompt_ids, completion_ids = enc.input_ids, out[:, enc.input_ids.size(1):]          # (B, P), (B, T)
    lengths = completion_lengths(completion_ids.tolist(), tok, end_token_ids(model, tok))
    T = completion_ids.size(1)
    completion_mask = (torch.arange(T)[None, :] < torch.tensor(lengths)[:, None]).long().to(model.device)  # (B, T)
    texts = [full_completion(tok.decode(ids[:n], skip_special_tokens=True))            # only the real tokens
             for ids, n in zip(completion_ids.tolist(), lengths)]
    return dict(prompt_ids=prompt_ids, prompt_mask=enc.attention_mask,
                completion_ids=completion_ids, completion_mask=completion_mask, texts=texts)
```

The function repeats each prompt G times, so the G answers to one question sit side by side. Padding on the left lines up the ends of the prompts, which is where generation starts. We sample at temperature 1 with no top-p or top-k filter, so the answers come from the model's real distribution. The later version of the paper also uses temperature 1.

Generation stops at the string `</answer>`, or at an end-of-text token, or at the length limit. The last token can carry an extra sign, such as `><`. We keep it, so that answer loses the format point. It happened once in the saved answers. When one answer stops early, `generate` fills the rest of its row with padding. For Qwen the padding token is the same token as end-of-text, so the ids alone cannot tell a sampled end from a filler.

`completion_lengths` decides from how the row stopped. An answer that stopped on `</answer>` ends with the token that completes the string. An answer that stopped on a sampled end token keeps that token, because the model chose it. An answer that hit the limit keeps everything.

> [!NOTE] A bug we fixed
> Our first version marked everything up to and including the first end-or-padding token. After a stop on `</answer>`, that token is padding the model never chose. It still entered the loss, the KL term (Step 5) and the length. The fixed mask, on three hand-made rows:

```text
mask, stopped on </answer>, then 2 padding tokens: tokens [' ', '5', ' </', 'answer', '>', '<|endoftext|>', '<|endoftext|>'] -> [1, 1, 1, 1, 1, 0, 0]
mask, stopped on a sampled <|im_end|>, then 1 padding token: tokens [' ', '5', '<|im_end|>', '<|endoftext|>'] -> [1, 1, 1, 0]
mask, hit the length limit: tokens [' ', '5', ' is', ' the', ' answer'] -> [1, 1, 1, 1, 1]
```

The mask is 1 for the tokens the model really wrote and 0 after. Every later step uses it, so padding never counts. The evaluation uses the same function for its lengths.

{{FIG:rk8_mask|In short: three answers of different lengths share one table. The mask is 1 where the model wrote a token and 0 where padding fills the row.}}

### Step 2: the log-probability of each token

To change the probability of an answer, we need the probability of each of its tokens. One forward pass over prompt plus answer gives them all.

```python
def per_token_logps(model, batch, temperature=1.0):
    """log pi(o_t | q, o_<t) for every completion token: the numbers that go into the ratio of Eq. 1."""
    ids = torch.cat([batch['prompt_ids'], batch['completion_ids']], 1)                  # (B, P + T)
    mask = torch.cat([batch['prompt_mask'], batch['completion_mask']], 1)               # (B, P + T)
    T = batch['completion_ids'].size(1)
    # The logits at position t predict token t + 1, so keep the T + 1 last positions and drop the very last one.
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=T + 1).logits[:, :-1].float()   # (B, T, V)
    logits = logits / temperature
    chosen = logits.gather(-1, batch['completion_ids'].unsqueeze(-1)).squeeze(-1)      # (B, T): score of the token
    return chosen - torch.logsumexp(logits, -1)                                         # (B, T): log softmax
```

A language model gives every token $$v$$ of its vocabulary a score, the logit $$z_v$$. Softmax turns the scores into probabilities: raise $$e$$ to each score, then divide by the sum. That is the standard rule, and [the maths page](/writings/deepseek-10-the-maths-from-zero/) builds it from zero. With a sampling temperature $$\tau$$, each score is divided by $$\tau$$ first:

$$
\pi_\theta(o_t \mid q, o_{\lt t}) = \frac{e^{z_{o_t}/\tau}}{\sum_{v} e^{z_v/\tau}}
$$

$$o_t$$ is the token that was written at place $$t$$, and $$o_{\lt t}$$ are the tokens before it. The sum runs over the whole vocabulary. Now take the logarithm. The log of a fraction is the log of the top minus the log of the bottom, and $$\log$$ undoes $$e$$:

$$
\log \pi_\theta(o_t \mid q, o_{\lt t}) = \frac{z_{o_t}}{\tau} - \log \sum_{v} e^{z_v/\tau}
$$

The last line of the code is this equation. `chosen` is the first term, and `torch.logsumexp` is the second. All logarithms here are natural ones.

By hand, take a vocabulary of four tokens with the scores 2, 1, 0 and -1, and $$\tau = 1$$. The model wrote the second token. The sum is $$7.389 + 2.718 + 1 + 0.368 = 11.475$$, and its logarithm is 2.440. So the log-probability is $$1 - 2.440 = -1.440$$, a probability of 0.237. Check: $$2.718 / 11.475 = 0.237$$.

Why logarithms at all? A long answer is a product of hundreds of probabilities, and such a product soon becomes too small for a computer to hold. A sum of logarithms stays an ordinary number.

One detail is easy to get wrong. The logits at position $$t$$ predict the token at position $$t+1$$. So for $$T$$ answer tokens we keep the last $$T+1$$ positions and drop the very last one. `gather` then picks the logit of the token that was really written.

{{SCENE:ds_r8_logps|Three rows of bars are the scores of four possible tokens at three places of an answer. Softmax turns each row into shares that add up to 1. Then only the written token of each row stays: shares 0.237, 0.810 and 0.610, with the logarithms -1.440, -0.211 and -0.494. The scores after the last token predict a token that nobody wrote, so that row is dropped.}}

The paper writes $$\pi_\theta(o_i \mid q)$$ for a whole answer. The model writes one token after another, so the probability of the answer is the product of the probabilities of its tokens. The log of a product is a sum of logs:

$$
\log \pi_\theta(o_i \mid q) = \sum_{t=1}^{|o_i|} \log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t})
$$

$$|o_i|$$ is the number of tokens in answer $$i$$. For the three tokens of the scene, the sum is $$-1.440 - 0.211 - 0.494 = -2.145$$. The code keeps the terms and does not add them up, because the loss of the next page works on each token.

We tested this function on a tiny random model with prompts of different lengths. Each padded row gives the same log-probabilities as the same row alone, up to rounding:

```text
5,488 weights, 4 answers of 6, 3, 1 and 5 tokens
per_token_logps against a full softmax of each row alone, no padding: largest difference 3.2e-07
```

That is not obvious. Padding on the left shifts the position numbers of a row, and our code does not correct them. It works because Qwen uses rotary position encodings, which only see the distance between two tokens. For a model with absolute position numbers, this function would need explicit `position_ids`.

> [!TAKEAWAYS] Key takeaways
> - The whole R1-Zero method fits in five short files, about 330 lines of Python: template, rewards, GRPO, loop and evaluation.
> - The template fixes only the shape of an answer. Our one addition, the prefilled ` <think>`, raised the base model's format score from 2 to 11 of 96 answers.
> - A group whose answers all get the same reward gives no reward signal. For independent answers and one pass-or-fail reward, that happens with probability $$p^G + (1-p)^G$$.
> - One answer earns 0, 1 or 2 points: one for the right number and one for the right shape. The later version of the paper adds the two with equal weight.
> - The format rule must reject empty and repeated blocks, and the number rule must not pay for "1/2" when the answer is 2. Our first version got both wrong.
> - On 400 held-out answers of each run, our accuracy rule and the math_verify procedure give the same score. Without a complete tag pair, both give 0 and the library does not run. Our format parser agrees with an independent regular expression. Neither check tests the extraction itself.
> - The mask must cover exactly the tokens the model wrote. The log-probability of each one is its logit minus the `logsumexp` of all logits.

Next: [GRPO as code](r1-grpo-as-code.md) turns these rewards and log-probabilities into one loss.

<!--PAGE
slug: r1-grpo-as-code
title: "GRPO as Code: Each Equation, Its Line, Its Test"
description: "The advantage, the ratio, the clip, the KL term and the masked mean as lines of Python, each tested against its equation, and the loss against TRL."
covers: "§2.2.1, Equations 1 to 3"
-->

A group of eight answers now has eight rewards, and every token has a log-probability. This page turns them into one number that training can lower. That number is the GRPO loss.

[The page before](part-8-train-a-reasoner-from-scratch.md) wrote the prompt, the rewards and the sampler. [Part 2](part-2-grpo.md) explains why GRPO has this form. Here each equation gets its line of code, a sum by hand and a test. The next page runs the training.

## From rewards to a loss {§2.2.1}

### Step 3: the group advantage (Eq. 3)

{{FIG:p8_map_grpo_update|You are here: the update half of grpo.py, from rewards to a loss.}}

> [!PAPER] · §2.2.1 · page 5
> [![Equation 3 of the paper: the advantage A_i is the reward r_i minus the mean of the group's rewards, divided by the standard deviation of the group's rewards](/img/papers/deepseek-r1/p8-eq3.png)](/img/papers/deepseek-r1/p8-eq3.png)
>
> **What it says:** $$A_i$$ is "the advantage, computed using a group of rewards": $$A_i = \frac{r_i - \text{mean}(\{r_1, \ldots, r_G\})}{\text{std}(\{r_1, \ldots, r_G\})}$$.
>
> **What it means:**
>
> Subtract the group average, and answers above average get a positive number while answers below get a negative one. Divide by the spread, and the numbers have the same size whether the rewards differ by 0.1 or by 2.
>
> If all G answers get the same reward, the spread is 0, and the equation as printed gives 0 divided by 0. Our code adds a tiny number below the line, so every advantage is 0. Then the group gives no reward signal, right or wrong: nothing pushes its answers up or down. Only the KL term of the loss still acts on it.

$$
A_i = \frac{r_i - \text{mean}(r_1, \ldots, r_G)}{\text{std}(r_1, \ldots, r_G)}
$$

This is Equation 3 of the paper, and [DeepSeekMath](https://arxiv.org/abs/2402.03300) gives the same rule in words in §4.1.2. Read it left to right. The advantage of answer $$i$$ is its reward $$r_i$$, minus the mean reward of its group. That difference is divided by the standard deviation of the group's rewards, the typical distance from the mean.

Both parts are design choices. Subtracting a baseline is an old idea of reinforcement learning: a good one keeps the average direction of the push and makes it less noisy. [Part 2](part-2-grpo.md#equation-3-the-group-is-the-baseline) gives the reason.

The group mean contains the answer itself. So subtracting it gives $$(G-1)/G$$ times what the mean of the other answers would give, which is 0.875 for 8 answers. For the plain policy gradient of whole answers, the average direction stays the same. The loss of this page also divides by the length of each answer, and then that promise no longer holds exactly.

The division by the standard deviation is a further change: it also decides how much each question counts. The division makes the push independent of the unit of the reward.

The paper does not say which standard deviation. We use the sample one, which divides by $$G-1$$, as TRL does:

$$
\text{std}(r_1, \ldots, r_G) = \sqrt{\frac{1}{G-1}\sum_{i=1}^{G}\big(r_i - \text{mean}\big)^2}
$$

With $$G$$ in place of $$G-1$$, every advantage would grow by the same factor, $$\sqrt{G/(G-1)}$$. For $$G = 8$$ that is 1.069. Our code also adds $$10^{-4}$$ below the line, so a group of equal rewards does not divide by zero. This is not in the paper. It changes an advantage of 1.3056 into 1.3054.

```python
def group_advantages(rewards, G):
    """Eq. 3: A_i = (r_i - mean(r_1..r_G)) / std(r_1..r_G), each answer against its own group."""
    r = rewards.view(-1, G)                                                             # (questions, G)
    mean, std = r.mean(1, keepdim=True), r.std(1, keepdim=True)                         # std with n - 1, as TRL
    return ((r - mean) / (std + 1e-4)).view(-1)                                         # (B,): 0 when all equal
```

A worked example with $$G = 4$$. The rewards are 2 (right and well formed), 0, 1 (well formed, wrong) and 0. The mean is 0.75.

The deviations are 1.25, -0.75, 0.25 and -0.75. Their squares add up to 2.75, and $$\sqrt{2.75/3} = 0.957$$. So the advantages are $$1.25/0.957 = 1.31$$, then -0.78, 0.26 and -0.78. Our function and Python's `statistics` module agree:

```text
Eq. 3, rewards of one group: [2.0, 0.0, 1.0, 0.0]
  mean 0.75  std (n - 1) 0.9574
  advantages (ours)      : [1.3054, -0.7833, 0.2611, -0.7833]
  advantages (statistics): [1.3054, -0.7833, 0.2611, -0.7833]
  all four the same reward: [0.0, 0.0, 0.0, 0.0]
```

We also gave the function 1,000 random groups of 8. Its largest difference from the equation, with the $$10^{-4}$$, was 0.

{{FIG:sk8_curve|In short: the four rewards of one group on a line. The group mean, 0.75, is the zero point. An answer to the right of it gets a positive advantage, and an answer to the left gets a negative one.}}

**One answer ahead of its group.** Say one answer gets 1 point and the other $$G-1$$ get 0. The mean is $$1/G$$. The best answer lies $$(G-1)/G$$ above it, and each other one lies $$1/G$$ below it. The squares add up to $$\frac{(G-1)^2}{G^2} + \frac{G-1}{G^2} = \frac{G-1}{G}$$. Divide by $$G-1$$ and take the root: the standard deviation is $$1/\sqrt{G}$$.

Divide the distances by it:

$$
A_{\text{best}} = \frac{(G-1)/G}{1/\sqrt{G}} = \frac{G-1}{\sqrt{G}}, \qquad A_{\text{other}} = -\frac{1}{\sqrt{G}}
$$

For our $$G = 8$$ that is $$+2.475$$ against $$-0.354$$: the advantage of the best answer is seven times as large as that of each other one. The $$10^{-4}$$ of our code makes them 2.474 and -0.353.

With two rules, a right answer is not always alone at the top. In a bad shape, it ties with a tidy wrong one.

How hard each token is pushed also depends on the length of its answer, as shown below. For R1-Zero's 16 answers it would be $$+3.75$$ against $$-0.25$$. This is why a larger group helps on hard questions. It is more likely to hold a success, and that success then stands out more.

The last line of the output is the case of equal rewards: four zero advantages. Such a group gives no reward signal. But the KL term of the next steps still pulls each token toward the reference model. With $$A = 0$$, $$\pi_\theta = 0.6$$, $$\pi_{ref} = 0.5$$ and $$\beta = 0.04$$, our loss still has a gradient:

```text
A = 0, pi_theta 0.6, pi_ref 0.5, beta 0.04: gradient of the loss on log pi_theta = 0.006667
```

That is $$\beta(1 - \pi_{ref}/\pi_\theta) = 0.04 \times (1 - 0.5/0.6)$$: a small pull back toward the reference. The section on slopes below derives this formula.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![DeepSeekMath, section 4.1.2: outcome supervision sets the advantages of all tokens in the output as the normalized reward](/img/papers/deepseek-r1/p8-math-outcome.png)](/img/papers/deepseek-r1/p8-math-outcome.png)
>
> **What it says:** outcome supervision "sets the advantages $$\hat{A}_{i,t}$$ of all tokens in the output as the normalized reward".
>
> **What it means:**
>
> The reward comes once, at the end of an answer. GRPO does not try to say which token earned it. Every token of answer $$i$$ gets the same advantage $$A_i$$.
>
> That is crude. But a token that appears in good and bad answers alike is pushed both ways, and those pushes partly cancel.

### Step 4: the clipped ratio (Eq. 1)

> [!PAPER] · §2.2.1 · page 5
> [![Equation 1 of the paper, the GRPO objective: the mean over the G outputs of the minimum of the probability ratio times the advantage and the clipped ratio times the advantage, minus beta times the KL divergence to the reference policy](/img/papers/deepseek-r1/p8-eq1.png)](/img/papers/deepseek-r1/p8-eq1.png)
>
> **What it says:** maximise, on average over questions and sampled groups, $$\frac{1}{G}\sum_{i=1}^{G}\left(\min\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)} A_i, \text{clip}\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)}, 1-\varepsilon, 1+\varepsilon\right) A_i\right) - \beta \mathbb{D}_{KL}(\pi_\theta \| \pi_{ref})\right)$$.
>
> **What it means:**
>
> The ratio compares the model now with the model that wrote the answers. A ratio of 1.3 means the answer has become 30% more likely since it was sampled. Multiplying by the advantage makes good answers more likely and bad ones less likely.
>
> The clip works like a speed limit on the incentive. Once the ratio has moved more than $$\varepsilon$$ in the right direction, the min picks the clipped value. That value is flat, so its gradient is zero, and this token stops pulling the model further.
>
> It is not a hard bound on how much the model can change. Other tokens, the KL term and the optimiser's momentum still move the weights, and a moved weight changes the probability of a clipped token too. The clip removes one reason to move far; it does not forbid it.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1 · page 13
> [![DeepSeekMath's Equation 3: the same GRPO objective written per token, with a mean over the tokens of each output, 1 over the length of o_i times the sum over t](/img/papers/deepseek-r1/p8-math-eq3.png)](/img/papers/deepseek-r1/p8-math-eq3.png)
>
> **What it says:** the GRPO objective, per token: $$\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\left[\frac{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,\lt t})}\hat{A}_{i,t}, \ldots\right]$$.
>
> **What it means:**
>
> The R1 paper writes the ratio for a whole answer. The paper GRPO comes from writes it for each token, then averages over the $$|o_i|$$ tokens of the answer. Our package follows this per-token form, and so does TRL.
>
> The two forms are not equal. The ratio of a whole answer is the product of its token ratios. Take two tokens with ratio 1.1, advantage 1, $$\varepsilon = 0.2$$ and no KL term. The whole answer gives $$\min(1.21, 1.2) = 1.2$$, and the mean over tokens gives 1.1.
>
> The per-token form is also safer with numbers. Small changes of 300 tokens multiply up, so the ratio of a whole answer can be huge or tiny. The ratio of one token usually stays closer to 1. Not always: the check against TRL below meets three exceptions.

**The ratio.** Its symbol here is $$\rho$$ (rho), and it belongs to token $$t$$ of answer $$i$$:

$$
\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,\lt t})} = e^{\,\log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t}) - \log \pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,\lt t})}
$$

The top is the probability under the weights we train now. The bottom is the probability under the weights that wrote the answer. The second form holds because $$e$$ undoes the logarithm, and a difference of logs is the log of a quotient. The code uses it: `torch.exp(logps - old_logps)`.

By hand: the old model gave a token 0.5 and the current one gives it 0.6. The ratio is $$0.6 / 0.5 = 1.2$$. From the logs, $$-0.511 - (-0.693) = 0.182$$, and $$e^{0.182} = 1.2$$.

Why a quotient, and not a difference? Because the samples come from the old model, and we want an average for the current one. Multiply each sample by the ratio, and the old probability cancels:

$$
\sum_{o} \pi_{old}(o)\, \frac{\pi_\theta(o)}{\pi_{old}(o)}\, f(o) = \sum_{o} \pi_\theta(o)\, f(o)
$$

$$f(o)$$ is any number that belongs to token $$o$$, such as a reward. The left side is an average over tokens of the old model, and the right side is one over tokens of the current model. This is called importance sampling, a standard tool that PPO also uses.

Try it with two tokens. The old model gives 0.5 and 0.5, the current one 0.6 and 0.4, and only the first token is worth a point. The plain average over old samples is 0.5. With the ratio it is $$0.5 \times 1.2 \times 1 = 0.6$$, the right value for the current model. For whole answers the per-token form is only an approximation, because the tokens before were also written by the old model.

**The loss.** Here is the per-token form of Equation 1, with a minus sign in front:

$$
L = -\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left[\min\left(\rho_{i,t}A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)A_i\right) - \beta\, D_{i,t}\right]
$$

This is the loss our code minimises. $$G$$ is the number of answers in a group, and $$|o_i|$$ is the number of tokens in answer $$i$$. $$A_i$$ is the advantage of Step 3. $$\varepsilon$$ sets the width of the clip, and $$\beta$$ is the weight of the KL term. $$D_{i,t}$$ is the KL term of Step 5, for the same token. The minus sign turns "maximise the objective" into "minimise the loss", which is what an optimiser does.

It is Equation 3 of DeepSeekMath in our notation. The average over questions, $$\mathbb{E}$$ in the paper, becomes a mean over the answers of the batch.

**The clip.** The clip and the min come from [PPO](https://arxiv.org/abs/1707.06347), Equation 7. $$\text{clip}(\rho, 1-\varepsilon, 1+\varepsilon)$$ keeps a ratio inside the interval: below it, the result is $$1-\varepsilon$$, and above it, $$1+\varepsilon$$. The min then takes the lower of the two products. So the clip can remove credit for a move, but it cannot add any.

Version 1 of the paper gives no value for $$\varepsilon$$. We use 0.2, the usual value of PPO and the default of TRL. The later version reports a much larger one, 10, but for the first RL stage of DeepSeek-R1, not for R1-Zero. [Part 2](part-2-grpo.md#the-settings-v1-does-not-give) discusses it. Four tokens show what the min and the clip do, with $$\varepsilon = 0.2$$:

```text
Eq. 1 term, A = +1, ratio 1.5: min(+1.50, +1.20) = +1.20
Eq. 1 term, A = +1, ratio 0.7: min(+0.70, +0.80) = +0.70
Eq. 1 term, A = -1, ratio 0.5: min(-0.50, -0.80) = -0.80
Eq. 1 term, A = -1, ratio 1.3: min(-1.30, -1.20) = -1.30
```

With a positive advantage, a ratio of 1.5 is cut to 1.2: the token has already gained enough, so this batch stops pushing it. A ratio of 0.7 is kept: the token lost ground, and it may climb back. With a negative advantage the mirror holds. A ratio of 0.5 counts as 0.8, flat, so the push down stops. A ratio of 1.3 keeps its full value: the bad token became more likely, and the loss keeps pushing it down.

So a token counts as clipped only in two cases: ratio below $$1 - \varepsilon$$ with a negative advantage, or above $$1 + \varepsilon$$ with a positive one. Only then does the min pick the flat branch. Our loss counts clipped tokens this way, the same way as TRL's `clip_ratio/region_mean`:

```text
  clipped? A = +1, ratio 1.5: yes
  clipped? A = +1, ratio 0.7: no
  clipped? A = -1, ratio 0.5: yes
  clipped? A = -1, ratio 1.3: no
```

The ratios 0.7 and 1.3 lie outside the interval, but they are not clipped. Our first version counted every ratio outside the interval, so it reported these two as clipped too.

> [!DEFINITION] Old policy and mini-batch
> The old policy $$\pi_{\theta_{old}}$$ is the model at the moment it wrote the answers. A mini-batch is a slice of those answers used for one optimiser step. When one set of answers is split into several mini-batches, the model changes after the first step. The later steps then see a ratio different from 1.

The ratio is not 1 only when the model changed since sampling. With one optimiser step per batch of answers, it is 1 and the clip never acts. The later version of the paper splits each batch into 16 mini-batches. We split ours into 2, so the second half of each step meets a real ratio.

### Step 5: the KL leash (Eq. 2)

> [!PAPER] · §2.2.1 · page 5
> [![Equation 2 of the paper: the KL divergence term equals pi_ref over pi_theta, minus the log of pi_ref over pi_theta, minus 1](/img/papers/deepseek-r1/p8-eq2.png)](/img/papers/deepseek-r1/p8-eq2.png)
>
> **What it says:** $$\mathbb{D}_{KL}(\pi_\theta \| \pi_{ref}) = \frac{\pi_{ref}(o_i \mid q)}{\pi_\theta(o_i \mid q)} - \log\frac{\pi_{ref}(o_i \mid q)}{\pi_\theta(o_i \mid q)} - 1$$.
>
> **What it means:**
>
> The reference model is a fixed copy. In our run it is the model from before training; R1-Zero replaced its copy every 400 steps. This term grows when the model drifts away from it, and the loss pays $$\beta$$ times that amount. It is a leash: the model can move, but every step away costs a little.
>
> The form $$x - \ln x - 1$$ is never negative and is 0 only at $$x = 1$$. It estimates the KL divergence from samples alone, without a sum over the whole vocabulary. [Part 2](part-2-grpo.md#equation-2-a-kl-that-is-never-negative) shows why the estimate is right on average, when the tokens are sampled from the current model $$\pi_\theta$$.
>
> In our loop that condition holds only for the first mini-batch of a step. After the first optimiser step, the model has changed, but the tokens were sampled by the old model. The KL we log for later mini-batches is then an estimate on old-policy samples, with no correction. It is close when the model moves little, but it is not exact. TRL computes the same thing, unless its `use_bias_correction_kl` setting is on. That setting multiplies each token's KL term by the ratio, which corrects the average, as shown below.

For one token, in the notation of our loss:

$$
D_{i,t} = x_{i,t} - \log x_{i,t} - 1, \qquad x_{i,t} = \frac{\pi_{ref}(o_{i,t} \mid q, o_{i,\lt t})}{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})}
$$

$$x_{i,t}$$ is the reference's probability of the token divided by the current model's. The form comes from [a 2020 note by John Schulman](http://joschu.net/blog/kl-approx.html), which DeepSeekMath cites for its Equation 4. It is never negative because the curve $$\log x$$ lies below the straight line $$x - 1$$ and touches it only at $$x = 1$$.

The code never divides. `log_r = ref_logps - logps` is $$\log x$$, and `torch.exp(log_r) - log_r - 1` is $$D$$. Four tokens:

```text
Eq. 2, pi_ref 0.5, pi_theta 0.5: 1.0000 - ln 1.0000 - 1 = 0.00000
Eq. 2, pi_ref 0.5, pi_theta 0.6: 0.8333 - ln 0.8333 - 1 = 0.01565
Eq. 2, pi_ref 0.5, pi_theta 0.4: 1.2500 - ln 1.2500 - 1 = 0.02686
Eq. 2, pi_ref 0.5, pi_theta 0.9: 0.5556 - ln 0.5556 - 1 = 0.14334
```

When the two models agree, the cost is 0. Moving a probability from 0.5 to 0.6 costs 0.016. Moving it from 0.5 to 0.9 costs 0.143, nine times more for four times the move. Small drifts are cheap and big ones are expensive.

**When the samples are old.** One token's value is not the KL. The average over many sampled tokens is, if the current model wrote them. Test it with two tokens. The reference and the old model give 0.5 and 0.5, and the current model gives 0.6 and 0.4. The table has both values: 0.01565 for the first token and 0.02686 for the second.

- The exact KL adds up probability times log-ratio over all tokens, here two: $$0.6 \log\frac{0.6}{0.5} + 0.4 \log\frac{0.4}{0.5} = 0.109393 - 0.089257 = 0.020136$$.
- Samples of the current model average to $$0.6 \times 0.01565 + 0.4 \times 0.02686 \approx 0.02014$$. That is the same.
- Samples of the old model average to $$0.5 \times 0.01565 + 0.5 \times 0.02686 \approx 0.02126$$. That is about 6% too high.

The repair is the ratio again, exactly as in Step 4. This is Equation 7 of the [DeepSeek-V3.2 paper](https://arxiv.org/abs/2512.02556):

$$
D_{i,t}^{\text{V3.2}} = \rho_{i,t}\,\big(x_{i,t} - \log x_{i,t} - 1\big)
$$

In the example the two ratios are 1.2 and 0.8. The old samples now average to $$0.5 \times 1.2 \times 0.01565 + 0.5 \times 0.8 \times 0.02686 \approx 0.02014$$. The R1 paper does not have this factor, so our package does not have it either.

### The whole loss, in one function

```python
def grpo_loss(logps, old_logps, ref_logps, advantages, mask, eps=0.2, beta=0.04):
    """Eq. 1 with Eq. 2, per token, as a loss to minimise (the paper maximises J, so the sign flips)."""
    ratio = torch.exp(logps - old_logps)                         # pi_theta / pi_theta_old, (B, T)
    clipped = torch.clamp(ratio, 1 - eps, 1 + eps)               # clip(ratio, 1 - eps, 1 + eps)
    A = advantages.unsqueeze(1)                                  # (B, 1): one advantage for every token of answer i
    surrogate = torch.min(ratio * A, clipped * A)                # the pessimistic one of the two
    log_r = ref_logps - logps                                    # log(pi_ref / pi_theta)
    kl = torch.exp(log_r) - log_r - 1                            # Eq. 2, always >= 0
    per_token = -(surrogate - beta * kl)                         # (B, T)
    m = mask.float()
    per_answer = (per_token * m).sum(1) / m.sum(1).clamp(min=1)  # 1/|o_i| sum over the tokens of answer i
    loss = per_answer.mean()                                     # 1/B sum over the answers in this call
    with torch.no_grad():   # sums and a token count, so the loop can take one token-weighted mean over a whole step
        # A token is clipped when the min of Eq. 1 picks the flat branch: ratio < 1 - eps with A < 0, or
        # ratio > 1 + eps with A > 0 (TRL's clip_ratio/region_mean counts the same tokens).
        is_clipped = ((ratio < 1 - eps) & (A < 0)) | ((ratio > 1 + eps) & (A > 0))
        stats = dict(kl_sum=(kl * m).sum().item(), clipped_sum=(is_clipped.float() * m).sum().item(),
                     tokens=m.sum().item())
    return loss, stats
```

Each line is one piece of the equations. $$B$$ is the number of answers in the batch, and $$T$$ is the length of the longest one:

| Line of code | In the equations | Shape |
|---|---|---|
| `ratio = torch.exp(logps - old_logps)` | $$\rho_{i,t}$$ | $$B \times T$$ |
| `clipped = torch.clamp(...)` | $$\text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)$$ | $$B \times T$$ |
| `A = advantages.unsqueeze(1)` | $$A_i$$, the same for every $$t$$ | $$B \times 1$$ |
| `surrogate = torch.min(...)` | the min of Eq. 1 | $$B \times T$$ |
| `log_r = ref_logps - logps` | $$\log x_{i,t}$$ | $$B \times T$$ |
| `kl = torch.exp(log_r) - log_r - 1` | $$D_{i,t}$$, Eq. 2 | $$B \times T$$ |
| `per_token = -(surrogate - beta * kl)` | $$\ell_{i,t}$$: the bracket, with the minus sign | $$B \times T$$ |
| `per_answer = ...` | $$\frac{1}{\lvert o_i \rvert}\sum_t$$ | $$B$$ |
| `loss = per_answer.mean()` | $$\frac{1}{B}\sum_i$$; for one group, $$B = G$$ | one number |

### The masked mean

A computer wants a full table, but answers have different lengths. So short rows hold padding, and the mask $$m_{i,t}$$ marks the real tokens with 1 and the padding with 0. Multiply by the mask, and each padding place adds 0 to the sum. Add up the mask itself, and you get the number of real tokens:

$$
\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \ell_{i,t} = \frac{\sum_{t=1}^{T} m_{i,t}\,\ell_{i,t}}{\sum_{t=1}^{T} m_{i,t}}, \qquad L = \frac{1}{B}\sum_{i=1}^{B} \frac{\sum_{t=1}^{T} m_{i,t}\,\ell_{i,t}}{\sum_{t=1}^{T} m_{i,t}}
$$

$$\ell_{i,t}$$ is `per_token`, the loss of one token. The left side is the paper's sum over real tokens, and the right side is what the code computes.

Work through one group with the rewards 2, 0, 1 and 0 of Step 3. The answers have 3, 2, 4 and 1 tokens. We choose the ratios: 1.5, 1.1, 0.9 for answer 1, then 0.7, 1.1, then 1.0, 1.3, 1.1, 0.9, and 1.3 for answer 4. We let the reference be the old policy, so $$x = 1/\rho$$.

For the first token of answer 1, the ratio is 1.5 and the clip cuts it to 1.2. So $$\ell = -(1.2 \times 1.3054 - 0.04 \times 0.0721) \approx -1.5637$$, from unrounded numbers. All of them, from `grpo_loss`:

```text
  answer 1: advantage +1.3054, token losses [-1.5637, -1.4358, -1.1747], mean -1.3914
  answer 2: advantage -0.7833, token losses [0.6295, 0.8618], mean +0.7456
  answer 3: advantage +0.2611, token losses [-0.2611, -0.312, -0.287, -0.2348], mean -0.2737
  answer 4: advantage -0.7833, token losses [1.0195], mean +1.0195
loss, grpo_loss +0.0250
without the mask +0.2221, one mean over all 10 tokens -0.2758
```

The loss is $$(-1.3914 + 0.7456 - 0.2737 + 1.0195)/4 = 0.0250$$. The last line shows two mistakes. Without the mask, the padding places (we filled them with a ratio of 2) change the result to 0.2221. One mean over all 10 tokens gives $$-0.2758$$, because long answers then count more than short ones.

{{SCENE:ds_r8_mean|A table of 4 answers by 4 places, with one bar for the loss of each token. The mask removes the six padding places. Each row becomes one mean: -1.391, +0.746, -0.274 and +1.020. The mean of the four is the loss, 0.025. One mean over all ten tokens would give -0.276.}}

The mean over tokens is a choice with a price. In a long answer, each token gets a smaller share of the push. Take two answers with the same negative advantage, the same ratios and no clipping. In the one with 200 tokens, each token gets a tenth of the reward push that it gets in the one with 20. That alone can make answers longer, with no better reasoning ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)). [The maths page on the GRPO objective](/writings/deepseek-the-maths-of-the-grpo-objective/#all-of-it-together) comes back to that.

### The slope: what one training step feels

Training never sees the loss itself. It sees the slope of the loss for every weight. PyTorch finds it with `loss.backward()`, but the formula is short, and it shows who pushes what. Take one token and call its log-probability $$s = \log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t})$$. Four small moves:

1. **The ratio.** $$\rho = e^{\,s - s_{old}}$$, and $$s_{old}$$ is a fixed number. The slope of $$e^s$$ is $$e^s$$, so the slope of $$\rho$$ is $$\rho$$ itself.
2. **The min.** Where it picks the plain product, the slope of $$\rho A_i$$ is $$\rho A_i$$. Where it picks the clipped value, that value is a fixed number, so the slope is 0. Write $$c_{i,t} = 0$$ for a clipped token and $$c_{i,t} = 1$$ for any other.
3. **The KL term.** $$x = e^{\,s_{ref} - s}$$, so the slope of $$x$$ is $$-x$$. And $$-\log x = s - s_{ref}$$ has the slope 1. Together the slope of $$x - \log x - 1$$ is $$1 - x$$.
4. **The means.** Each token carries the factor $$1/(B\,|o_i|)$$, and the loss has a minus sign in front of the min. $$B$$ is the number of answers in the mean. For one group it equals $$G$$. Our training loop keeps groups of $$G = 8$$ but takes the mean over mini-batches of 16 answers, so there $$B = 16$$.

$$
\frac{\partial L}{\partial \log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t})} = \frac{1}{B\,|o_i|}\Big[-c_{i,t}\,\rho_{i,t}\,A_i + \beta\,(1 - x_{i,t})\Big]
$$

We derived this one ourselves; the paper does not print it. It holds away from the corner of the clip. The loss has a corner at $$1 + \varepsilon$$ when the advantage is positive, and at $$1 - \varepsilon$$ when it is negative. Exactly there, PyTorch follows its own convention for the slope.

A training step goes against the slope. So a negative slope is a push up for this token, and a positive one is a push down.

It is a push, not a promise. All tokens share the same weights, so the gradient for the weights $$\theta$$ adds up every push. With $$s_{i,t}$$ for the log-probability of token $$t$$ in answer $$i$$:

$$
\nabla_\theta L = \sum_{i,t} \frac{\partial L}{\partial s_{i,t}}\, \nabla_\theta s_{i,t}
$$

This is the chain rule. Say two answers start with the same word, have the advantages $$+1$$ and $$-1$$, and have 2 and 4 tokens. At ratio 1 and without the KL term, that word gets $$-\frac{1}{2} + \frac{1}{4} = -\frac{1}{4}$$, times $$1/B$$. The two pushes do not cancel, and the shorter answer wins.

By hand, take token 2 of answer 1 above: $$\rho = 1.1$$, $$A_1 = 1.3054$$, $$x = 1/1.1 = 0.909$$, $$B = 4$$ and $$|o_1| = 3$$. The first part is $$-1.1 \times 1.3054 = -1.4359$$. The second is $$0.04 \times 0.0909 = 0.0036$$. The sum is $$-1.4323$$, and a twelfth of it is $$-0.1194$$.

The reward pushes the token up, and the KL term pulls back about 400 times more weakly. Token 1 of the same answer is clipped. Only its KL part is left, $$0.04 \times (1 - 0.667)/12 = +0.0011$$.

{{FIG:rk8_tug|In short: two forces act on one token. The reward pushes with ratio times advantage, here 1.4359. The KL term pulls back toward the reference, here with 0.0036. When the token is clipped, the first force is gone.}}

Two more links lead to the weights. The slope of a token's log-probability for the logit of token $$v$$ is

$$
\frac{\partial \log \pi_\theta(o_t)}{\partial z_v} = \frac{1}{\tau}\big(y_v - \pi_\theta(v)\big)
$$

where $$y_v$$ is 1 for the token that was written and 0 for all others. It follows from the equation of Step 2. The first term, $$z_{o_t}/\tau$$, has the slope $$1/\tau$$ only for the written token. The slope of the `logsumexp` is $$1/\tau$$ times the softmax share.

So for the scores 2, 1, 0 and -1 with the second token written, the slopes are $$-0.644$$, $$+0.763$$, $$-0.087$$ and $$-0.032$$. They add up to 0. Raising the score of the written token raises its log-probability, and raising any other score lowers it.

These slopes do not yet say which way training pushes. The sign of the loss slope decides that. Take a token that is not clipped. The reward term alone pushes it up when its advantage is positive, and down when it is negative. The KL term can weaken that push, or even reverse it. From the logits to the weights, backpropagation does the rest.

**The test.** A slope says how much the loss changes for a small move. So make small moves and measure. We did that for `grpo_loss` alone, and for the whole path from the weights of a tiny random model to the loss:

```text
grpo_loss, 50 random batches of 8 answers: largest difference from the two plain sums 4.4e-16
its slope for each log-probability: from the formula 2.2e-16, from small moves 1.1e-10
gradient of the loss for all weights: size 1.3637; slopes along 20 random directions differ from small moves by at most 1.8e-05
```

The first two lines compare our function with the equations, written as plain loops. The comparison with the slope formula covers every log-probability. The one with small moves covers three places in each batch. The third moves all 5,488 weights at once, along random directions. Its error is larger because `per_token_logps` works in float32.

### What the log keeps

For the log, the function returns sums, not means: the total KL, the number of clipped tokens and the number of real tokens. The loop adds them over all slices of a step and divides once. Slices hold different numbers of tokens, so an average of slice means would weight them wrongly, and our first version did exactly that:

$$
\text{KL per token} = \frac{\sum_{k} S_k}{\sum_{k} n_k}
$$

$$S_k$$ is the sum of the KL terms in slice $$k$$ (`kl_sum`), and $$n_k$$ is its number of real tokens (`tokens`). Take one slice of 100 tokens with a mean of 0.1 and one of 300 tokens with a mean of 0.3. The sums are 10 and 90, so the true mean is $$100/400 = 0.25$$. The average of the two slice means is 0.20.

This number weights tokens equally, and the loss weights answers equally. So the logged KL is not exactly the KL part of the loss. TRL also takes the mean over tokens inside one call of its loss. Over several calls it then averages those means.

## The loss against TRL

**Method 2, with TRL.** TRL's `GRPOTrainer` has a method, `_compute_loss`, that takes the same tensors: prompt and answer tokens, masks, advantages, old and reference log-probabilities. We built a trainer around the same model and called that method directly, so this is TRL's own code.

The batch is 8 real answers of Qwen2.5-0.5B-Instruct to 2 GSM8K questions. Real rewards of 8 short answers are often all equal, and then every advantage is 0. Fixed rewards turn every term on. The three policies should also differ, so we took two optimiser steps first. The reference is the start, the old policy comes after one step, and the current one after two.

This is a stress test of the formula, not a picture of training. In real training the old policy is always the model that wrote the answers.

```text
== (b) our loss against TRL on one fixed batch
batch: 2 questions x 4 completions, completion tensor (8, 96), 694 real completion tokens
fixed rewards used for the check: [2.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 2.0]
advantages: [1.3054, -0.7833, 0.2611, -0.7833, 0.0, 0.0, -1.2246, 1.2246]
epsilon 0.2, beta 0.04, TRL use_bias_correction_kl=False:
  tokens clipped, ours 0.0202, TRL clip_ratio/region_mean 0.0202
  mean KL per token, ours 0.273503, TRL kl 0.273503
  loss, ours: +64.69831085
  loss, TRL 1.18.2 GRPOTrainer._compute_loss: +64.69834900
  |difference|: loss 3.81e-05, per-token log-probs 1.30e-06, gradient of lm_head 1.29e-02
  relative difference of the two losses: 5.9e-07
  our loss on the log-probs TRL computed: +64.69834900, |difference| from TRL 0.00e+00
epsilon 0.02, beta 0.04, TRL use_bias_correction_kl=False:
  tokens clipped, ours 0.1254, TRL clip_ratio/region_mean 0.1254
  mean KL per token, ours 0.273503, TRL kl 0.273503
  loss, ours: +64.70719147
  loss, TRL 1.18.2 GRPOTrainer._compute_loss: +64.70722961
  |difference|: loss 3.81e-05, per-token log-probs 1.30e-06, gradient of lm_head 8.20e-03
  relative difference of the two losses: 5.9e-07
  our loss on the log-probs TRL computed: +64.70722961, |difference| from TRL 0.00e+00
epsilon 0.2, beta 0.04, TRL use_bias_correction_kl=True:
  tokens clipped, ours 0.0202, TRL clip_ratio/region_mean 0.0202
  mean KL per token, ours 0.273503, TRL kl 9.148457
  loss, ours: +64.69831085
  loss, TRL 1.18.2 GRPOTrainer._compute_loss: +65.01915741
  |difference|: loss 3.21e-01, per-token log-probs 1.30e-06, gradient of lm_head 1.50e+02
  relative difference of the two losses: 4.9e-03
  our loss on the log-probs TRL computed: +64.69834900, |difference| from TRL 3.21e-01
```

[![Terminal output of r1_part8_check.py: the equations on small numbers, then our loss against TRL's loss](/img/papers/deepseek-r1/r1_part8_check-run.png)](/img/papers/deepseek-r1/r1_part8_check-run.png)

Read the first two settings, which use the KL of Eq. 2. Our share of clipped tokens equals TRL's `clip_ratio/region_mean`: 0.0202 at $$\varepsilon = 0.2$$ and 0.1254 at $$\varepsilon = 0.02$$. Our mean KL per token equals TRL's `kl`: 0.273503.

The two losses differ by $$3.81 \times 10^{-5}$$ on a loss of about 64.7, a relative difference of $$5.9 \times 10^{-7}$$. Where does that come from? Not from the formula.

TRL computes the log-probabilities itself, through its own path to the output layer, and they differ from ours by at most $$1.3 \times 10^{-6}$$: float32 rounding. The ratio is an exponential of a log-probability difference, and a few ratios here are huge, so a tiny rounding difference becomes a visible one. The last line of each setting settles it. Fed with the log-probabilities TRL computed, our `grpo_loss` gives exactly TRL's loss: the difference is 0.00e+00.

### Why is this loss 64.7?

A loss of 64.7 looks wrong. The advantages are near 1, and a normal ratio is near 1 too. So we made the same batch again and looked at the tokens with the largest ratios:

```text
first AdamW step: 494,032,768 weights, 0.7332 of them moved by 0.9 to 1.1 learning rates, largest move 1.272
the batch of the TRL check: 694 real tokens, loss 64.6983
largest ratios (current policy / old policy):
  answer 7, token 1 ' First': advantage -1.2246, probability at sampling 0.325, after step 1 8.56e-06, after step 2 0.198, ratio 2.311e+04
  answer 4, token 1 ' First': advantage -0.7833, probability at sampling 0.184, after step 1 9e-06, after step 2 0.123, ratio 1.362e+04
  answer 2, token 1 ' First': advantage -0.7833, probability at sampling 0.184, after step 1 9e-06, after step 2 0.123, ratio 1.362e+04
```

Three tokens make 64.63 of the 64.70. All three are the same word, " First", at the start of an answer with a negative advantage. The model wrote it with an ordinary probability, 0.184 or 0.325. The first optimiser step pushed it down to about 0.00001, and the second step brought it back. The old policy of this test is the model between the two steps, so the ratio is 0.198 divided by 0.00000856, about 23,000.

Real training would divide by the probability at sampling: $$0.198 / 0.325 = 0.61$$. That is below 0.8 with a negative advantage, so the token would be clipped. The huge loss comes from our choice of old policy.

{{FIG:rk8_dip|In short: the probability of the word " First" in answer 7. It was 0.325 when the answer was written, fell to about 0.00001 after one step, and came back to 0.198 after the next. The ratio compares the last two.}}

Two lessons. The clip is one-sided: it limits the credit for a good move, never the bill for a bad one. And one optimiser step can move a single token very far, even at a learning rate of $$3 \times 10^{-6}$$. The next page shows why the first step of AdamW is such a large one.

### A default that changes the method

The third setting is a surprise worth knowing. TRL 1.18 has a setting, `use_bias_correction_kl`, that is on by default. It multiplies each token's KL term by the ratio: the V3.2 form of Step 5. With it on, TRL's loss is 65.019 and ours is 64.698, and TRL's logged KL is 9.148457 instead of 0.273503. That is not Eq. 2 of the R1 paper, so for R1 we turn it off. A library default can quietly change your method.

Two more defaults matter: `loss_type` is `'dapo'`, a different average, and `beta` is 0, so there is no KL term. For our loss, set `loss_type='grpo'` and a `beta` above 0.

The setting changes training even when every ratio is 1. The ratio is 1 there, but its slope is not 0. By the product rule, the slope of $$\rho\,(x - \log x - 1)$$ at $$\rho = 1$$ is

$$
(x - \log x - 1) + (1 - x) = -\log x
$$

Without the factor the slope is $$1 - x$$. For $$x = 0.5$$ the two are 0.693 and 0.5. Near $$x = 1$$ they almost agree. Each slope is then multiplied by the gradient of the token's log-probability. With $$-\log x$$, the average of these products is the gradient of the true KL, for a fixed text before the token. With $$1 - x$$ it is not.

[The maths page](/writings/deepseek-the-maths-of-the-grpo-objective/#the-kl-term) works an example. Our check also shows the effect on the gradient. With the setting off, the slopes of the output layer (`lm_head`) differ from TRL's by at most 0.013. With it on, the largest difference is 150. We did not compare long training runs.

> [!TAKEAWAYS] Key takeaways
> - GRPO needs no critic. Each answer is compared with its own group: $$A_i = (r_i - \text{mean})/\text{std}$$. With the small number our code adds to the std, a group of equal rewards gives advantages of 0. Only the KL term still acts on it.
> - When one of $$G$$ answers earns more and all the others tie, it gets the advantage $$(G-1)/\sqrt{G}$$, without that small number. That is 2.475 for a group of 8.
> - The ratio is $$e$$ to a difference of log-probabilities. It corrects for samples that an older model wrote.
> - The clip of Eq. 1 only acts when the model has changed since sampling, which is why the answers are split into mini-batches. It removes an incentive; it is not a hard bound on the change.
> - The mask and the two means decide the weights. Each answer counts the same, and each real token counts $$1/|o_i|$$ of its answer.
> - The slope for one token is $$-\rho A + \beta(1-x)$$, divided by $$B\,|o_i|$$, where $$B$$ counts the answers in the mean. A clipped token keeps only the KL part. Small moves of the weights confirm it.
> - On the same log-probabilities, our loss equals TRL 1.18's `GRPOTrainer._compute_loss` exactly. This holds once TRL's default `use_bias_correction_kl=True` (a later DeepSeek-V3.2 change) is turned off.
> - The loss of 64.7 in that check came from three tokens whose probability collapsed after one step and came back after the next. The test used the model in between as its old policy, which training never does.

Next: [the laptop run](r1-the-laptop-run.md) puts this loss in a loop and trains two small models.

<!--PAGE
slug: r1-the-laptop-run
title: "The Laptop Run: What 122 Steps of GRPO Did"
description: "The training loop and a held-out test. Two models improved their format, but only one gave more right answers. Then the same recipe with TRL."
covers: "§2.2, §2.2.4, Figure 3, §4.1"
-->

What can a laptop teach a small pretrained model with nothing but two rule checks? This page runs the recipe twice and reports both results, the good one and the bad one.

[The first page](part-8-train-a-reasoner-from-scratch.md) wrote the prompt, the rewards and the sampler. [The second](r1-grpo-as-code.md) turned them into the GRPO loss and tested it. What is missing is the loop around them, and a fair test before and after.

## The loop {§2.2}

{{FIG:p8_map_train|You are here: train.py repeats sample, score, compare and update, and writes one log line per step.}}

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, later version · §2.1 · page 3
> [![The later version of the paper: to train DeepSeek-R1-Zero, the learning rate is 3e-6, the KL coefficient 0.001, the sampling temperature 1; 16 outputs per question; each rollout of 8,192 outputs is randomly split into 16 mini-batches](/img/papers/deepseek-r1/p8-long-hparams.png)](/img/papers/deepseek-r1/p8-long-hparams.png)
>
> **What it says:** "learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1"; "we sample 16 outputs" for each question, with a maximum length of "32,768 tokens before the 8.2k step and 65,536 tokens afterward"; "Every 400 steps, we replace the reference model"; each rollout of 8,192 outputs is "randomly split into 16 mini-batches".
>
> **What it means:**
>
> Version 1 of the paper gives no settings for GRPO. The later, longer version does, and these are the numbers above. R1-Zero trained for 10,400 steps. Answers could be up to 32,768 tokens long until step 8,200 and up to 65,536 tokens after it. One training step is 32 questions with 16 answers each, 512 answers.
>
> One rollout writes 8,192 answers, 16 steps' worth, and they are used in 16 mini-batches of 512, one optimiser step each. So 10,400 steps are 650 rollouts.
>
> In our own logs, a "step" is one rollout, and it holds 2 optimiser steps. Keep that in mind when you compare the two counts.
>
> We copy what fits on a laptop: the learning rate of 3e-6, temperature 1, and the split into mini-batches. Everything else is smaller. One rollout of ours is 4 questions with 8 answers each, at most 300 new tokens, split into 2 mini-batches of 16. Our KL weight $$\beta$$ is 0.04, TRL's old default and 40 times the paper's value. Our reference model stays frozen for the whole run. That is our choice for a short run; the later paper replaces its reference with the current policy every 400 steps.

The settings of our run, as the script printed them:

```text
config: {"model": "Qwen/Qwen2.5-0.5B-Instruct", "steps": 400, "minutes": 80.0, "questions": 4, "G": 8, "max_new_tokens": 300, "temperature": 1.0, "lr": 3e-06, "eps": 0.2, "beta": 0.04, "minibatches": 2, "micro": 8, "seed": 0}
```

Here is the loop. It is the five steps above, in order:

```python
def train(cfg, policy, tok, data, log, jsonl_path, samples_path):
    random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    ref = copy.deepcopy(policy).eval().requires_grad_(False)           # pi_ref: frozen copy of the start
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg['lr'], betas=(0.9, 0.99), weight_decay=0.0)
    G, start, samples = cfg['G'], time.time(), []
    open(jsonl_path, 'w').close()
    log(f'memory at the start: {memory_gb():.1f} GB')
    for step in range(1, cfg['steps'] + 1):
        qs = random.sample(data, cfg['questions'])
        # 1. Sample a group of G answers per question from the current policy (pi_old).
        policy.eval()
        batch = sample_group(policy, tok, [make_prompt(q['question']) for q in qs], G,
                             cfg['max_new_tokens'], cfg['temperature'])
        # 2. Score every answer with the two rules, then compare it with its own group (Eq. 3).
        gold = [q['gold'] for q in qs for _ in range(G)]
        acc = torch.tensor([accuracy_reward(t, g) for t, g in zip(batch['texts'], gold)])
        fmt = torch.tensor([format_reward(t) for t in batch['texts']])
        rewards = acc + fmt                                              # (B,)
        adv = group_advantages(rewards, G).to(policy.device)           # (B,)
        # 3. Log-probs of pi_old and pi_ref, once, before any update of this step.
        B = rewards.numel()
        with torch.no_grad():
            old = torch.cat([per_token_logps(policy, rows(batch, slice(i, i + cfg['micro'])), cfg['temperature'])
                             for i in range(0, B, cfg['micro'])])
            refl = torch.cat([per_token_logps(ref, rows(batch, slice(i, i + cfg['micro'])), cfg['temperature'])
                              for i in range(0, B, cfg['micro'])])
        # 4. Split the answers into mini-batches; one optimiser step each. From the second one on, pi_theta != pi_old.
        policy.train()
        order, stats = torch.randperm(B), []
        for mb in order.chunk(cfg['minibatches']):
            opt.zero_grad()
            for idx in mb.split(cfg['micro']):
                sub = rows(batch, idx.to(policy.device))
                logps = per_token_logps(policy, sub, cfg['temperature'])
                loss, st = grpo_loss(logps, old[idx], refl[idx], adv[idx], sub['completion_mask'],
                                     cfg['eps'], cfg['beta'])
                (loss * len(idx) / len(mb)).backward()                  # mean over the mini-batch
                stats.append(st)                                        # plain floats, no tensors kept
                del sub, logps, loss
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        # 5. Log the step.
        # KL and clipped share: one mean over every real token of the step (each slice has a different token count).
        lengths = batch['completion_mask'].sum(1).float()
        tokens = sum(s['tokens'] for s in stats)
        row = dict(step=step, reward=rewards.mean().item(), acc=acc.mean().item(), fmt=fmt.mean().item(),
                   length=lengths.mean().item(), kl=sum(s['kl_sum'] for s in stats) / tokens,
                   clipped=sum(s['clipped_sum'] for s in stats) / tokens,
                   zero_std_groups=(rewards.view(-1, G).std(1) == 0).float().mean().item(),
                   seconds=round(time.time() - start, 1))
        texts = batch['texts']
        del batch, old, refl, adv
        free_memory(policy.device)
        row['rss_gb'] = round(memory_gb(), 2)
        with open(jsonl_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        log(f"step {step:4d}  reward {row['reward']:.3f}  acc {row['acc']:.3f}  format {row['fmt']:.3f}  "
            f"length {row['length']:6.1f}  kl {row['kl']:.5f}  clipped {row['clipped']:.4f}  "
            f"memory {row['rss_gb']:.1f} GB  {row['seconds']:.0f} s")
        if step in (1, 2, 3) or step % 25 == 0:
            samples.append(dict(step=step, question=qs[0]['question'], gold=qs[0]['gold'],
                                answers=[dict(text=t, acc=a.item(), fmt=f.item())
                                         for t, a, f in zip(texts[:G], acc[:G], fmt[:G])]))
            with open(samples_path, 'w') as f:
                json.dump(samples, f, indent=1)
        if time.time() - start > cfg['minutes'] * 60:
            log(f'time budget of {cfg["minutes"]} minutes reached after step {step}')
            break
    return policy
```

Before the first step, `copy.deepcopy` makes the reference model, and `requires_grad_(False)` freezes it. Each step then does the following:

1. Pick 4 random training questions and sample 8 answers to each with the current model (one rollout).
2. Score the 32 answers with the two rules, and turn the scores into advantages, group by group.
3. Compute the log-probabilities of the old policy and of the reference, once, without gradients. They do not change during the step.
4. Shuffle the 32 answers into 2 mini-batches of 16. For each, compute the loss in slices of 8 to save memory and add up the gradients. Then clip their total size to 1 and take one AdamW step. The next two sections work out these lines.
5. Write one line of JSON with the mean rewards, the mean length, the KL, the share of clipped tokens and the memory the process uses. The KL and the clipped share are averaged over every real token of the step. Then free the memory the step left behind.

Every 25 steps it also saves the 8 answers to the first question, so we can read what the model writes.

### The slices add up

Step 4 computes the loss in slices of 8, but the equation wants one mean over the 16 answers of a mini-batch. Let slice $$k$$ hold $$b_k$$ of the $$b$$ answers and have the mean loss $$L_k$$. The sum of its answers is $$b_k L_k$$. Add the sums and divide by $$b$$:

$$
L = \sum_{k} \frac{b_k}{b}\, L_k
$$

That is the line `(loss * len(idx) / len(mb)).backward()`. PyTorch adds up the gradients of several `backward()` calls, so the result is the gradient of the whole mini-batch. With slices of 3 and 1 answers and mean losses 2 and 6, the sum is $$\frac{3}{4} \times 2 + \frac{1}{4} \times 6 = 3$$. A plain average would give 4. On the tiny model of the page before, the slices and the whole batch agree to $$10^{-16}$$.

### Two limits on the step

> [!DEFINITION] Gradient clipping
> `clip_grad_norm_` scales all gradients down together when their total size is above a limit (here 1). It is a different thing from the clip of Eq. 1, which acts on the ratio of each token.

$$
g \leftarrow g \times \min\Big(1,\ \frac{c}{\lVert g \rVert}\Big)
$$

$$g$$ is the list of all gradients, $$\lVert g \rVert$$ is its length (the root of the sum of squares), and $$c$$ is the limit. The gradient $$(3, 4)$$ has the length $$\sqrt{9 + 16} = 5$$. With $$c = 1$$ it becomes $$(0.6, 0.8)$$: the same direction, length 1. The rule comes from [Pascanu et al. (2012)](https://arxiv.org/abs/1211.5063). It guards against one batch with a huge gradient.

With AdamW, this guard is weaker than it looks, and the first step shows it best. Adam ([Kingma and Ba, 2014](https://arxiv.org/abs/1412.6980)) keeps two running averages for each weight: $$m$$ of the gradient and $$v$$ of its square. Both start at 0. After the first gradient $$g$$, they are $$m = (1-\beta_1)\,g$$ and $$v = (1-\beta_2)\,g^2$$. Adam then divides out the two factors, because an average that starts at 0 is too small at first. What is left is $$g$$ and $$g^2$$, and the step divides the first by the root of the second:

$$
\Delta w = -\eta\, \frac{g}{\sqrt{g^2} + \epsilon} \approx -\eta \times \text{sign}(g)
$$

$$\Delta w$$ is the change of one weight, $$\eta$$ is the learning rate, and $$\epsilon = 10^{-8}$$ prevents a division by zero. It also makes the step smaller when a gradient is tiny. It is not the $$\varepsilon$$ of the clip. These $$\beta_1$$ and $$\beta_2$$ are Adam's own settings, 0.9 and 0.99 here, not the KL weight. Our weight decay is 0, so AdamW and Adam are the same here.

So the size of the gradient cancels, as long as it is much larger than $$\epsilon$$. Gradients of 0.5 and of 0.0005 give the same first move:

```text
first AdamW step for the gradients 0.5, -0.5, 0.0005, -0.0005: ['-3.000e-06', '3.000e-06', '-3.000e-06', '3.000e-06']
```

Halving all gradients changes almost nothing, and so clipping hardly shrinks this step. Only gradients near $$\epsilon$$ move their weight less: a gradient of $$10^{-8}$$ gives half a learning rate, and one of $$10^{-9}$$ about a tenth. Most weights move by about a full learning rate at once, each in the direction the first batch prefers. In the TRL check, 73% of the 494 million weights moved by 0.9 to 1.1 learning rates in the first step.

The largest move was 1.272 learning rates, which seems to break the rule. It is rounding. A float32 number between 32 and 64 can only change in steps of $$2^{-18}$$, and that is 1.272 times $$3 \times 10^{-6}$$.

Each move is tiny, but they all work together. That is how one step could take the word " First" from 0.325 to 0.00001. Later steps are calmer: gradients that change their sign from batch to batch cancel in $$m$$, but not in $$v$$.

We did not use a warm-up, which starts with a smaller learning rate. It is the usual cure.

## The evaluation

{{FIG:p8_map_eval|You are here: eval.py answers 200 held-out questions and scores them with the same rules.}}

```python
"""Held-out check: greedy answers to GSM8K test questions, scored with the same two rules as in training."""
import torch
from .template import make_prompt, full_completion
from .rewards import accuracy_reward, format_reward
from .grpo import end_token_ids, completion_lengths


@torch.no_grad()
def evaluate(model, tok, problems, max_new_tokens=300, batch=32):
    model.eval()
    end_ids = end_token_ids(model, tok)
    out = []
    for i in range(0, len(problems), batch):
        chunk = problems[i:i + batch]
        enc = tok([make_prompt(p['question']) for p in chunk], return_tensors='pt', padding=True,
                  padding_side='left').to(model.device)
        # Greedy, with no repetition penalty: the Instruct model's own generation config would add one of 1.1.
        gen = model.generate(**enc, do_sample=False, repetition_penalty=1.0, max_new_tokens=max_new_tokens,
                             stop_strings=['</answer>'], tokenizer=tok, pad_token_id=tok.pad_token_id)
        rows = gen[:, enc.input_ids.size(1):].tolist()
        for p, ids, n in zip(chunk, rows, completion_lengths(rows, tok, end_ids)):   # n: tokens really written
            text = full_completion(tok.decode(ids[:n], skip_special_tokens=True))
            out.append(dict(question=p['question'], gold=p['gold'], text=text, length=n,
                            acc=accuracy_reward(text, p['gold']), fmt=format_reward(text)))
    n = len(out)
    summary = dict(n=n, acc=sum(o['acc'] for o in out) / n, fmt=sum(o['fmt'] for o in out) / n,
                   length=sum(o['length'] for o in out) / n)
    return summary, out
```

The evaluation uses the first 200 questions of the GSM8K test split. The model never trains on them. It answers each one greedily, the most likely token every time, with the same limit of 300 new tokens. We set `repetition_penalty=1.0` on purpose.

The Instruct model's own generation settings add a repetition penalty of 1.1, which would quietly change "the most likely token" into "the most likely token after a penalty". Our first evaluation had that penalty; this one does not. The paper reports pass@1: it samples 4 to 64 answers to each question at temperature 0.6 and takes the share that is right. One greedy answer is cheaper, and it gives the same result every time.

## The run: first try, the base model

R1-Zero starts from a base model, so we did too: Qwen2.5-0.5B, a model of 0.5 billion parameters that was never tuned to follow instructions. Before training, it answered 10% of the 200 held-out questions correctly, and 35.5% of its greedy answers passed the format parser:

```text
BEFORE training: accuracy 0.100  format 0.355  mean length 98.9 tokens  (102 s)
before: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
before: our format parser and an independent regular expression agree on 200 of 200 answers
```

We gave this run 20 minutes, to keep most of our time budget for the second model. It made 35 steps. In windows of 10 steps:

```text
== base model: 35 steps in 20 minutes
steps    accuracy  format  length  KL      clipped  equal-reward groups  seconds per step     max RSS GB
  1- 10     0.044   0.762    47.5   2.654   0.0104                 0.35              34.3            1.5
 11- 20     0.050   0.894    54.2   0.209   0.0014                 0.42              36.8            1.3
 21- 30     0.041   0.872    43.7   0.224   0.0006                 0.28              37.4            1.3
 31- 35     0.031   0.944    34.1   0.241   0.0016                 0.50              27.9            1.3
base model, largest KL of one step: 24.257 at step 1; median KL 0.204
```

Each number is a plain mean of the values of its steps, except the last column, which is the largest value. So a step with few tokens counts as much as one with many, also for the KL. One mean over all tokens of steps 1 to 10 would give a KL of 7.284. Step 1 had the longest answers and the largest KL.

{{FIG:p8_reward_base|The base model run. Trailing 10-step averages: each of the first nine points averages the steps so far. The tables use separate windows, so their numbers differ. The format reward climbs to about 0.9 within 15 steps. The accuracy reward stays near 0.04 the whole time.}}

{{FIG:p8_length_base|Answer length in the base model run, as trailing 10-step averages again, not the windows of the table. Answers get shorter, not longer: they drop from about 140 tokens at step 1 to between about 30 and 60 tokens.}}

The format reward was 0.762 in the first 10 steps and 0.944 in the last 5. The accuracy reward stayed between 0.031 and 0.050. And the answers got much shorter, from 139.9 tokens at step 1 to 34.1 tokens on average in steps 31 to 35. The held-out test after training shows the same thing on new questions:

```text
AFTER training: accuracy 0.040  format 0.985  mean length 37.3 tokens  (51 s)
after: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
after: our format parser and an independent regular expression agree on 200 of 200 answers
```

Format went from 35.5% to 98.5%, but accuracy fell from 10% to 4%, and the mean answer shrank from 98.9 to 37.3 tokens. On this model and in this short run, the shape improved and the accuracy did not. Neither number measures reasoning by itself.

The samples show what the model writes. Here are three answers at step 2 and three at step 25:

```text
== base model, training step 2, gold answer 10
Q: At the burger hut, you can buy a burger for $5, french fries for $3, and a soft drink for $3.  If you order a special burger meal, you get all 3 of th...
  [accuracy 0, format 1] '<think> reasoning process here </think>\n<answer> Boone has eaten all but 1 of his burger meals </answer>'
  [accuracy 0, format 0] '<think> Burger-Broblems </think>. <answer> Joe eats at an awesome burger shack </answer>'
  [accuracy 0, format 0] "<think> calculating with burger marketing </think> <answer> (burger meals relate relationship 1 )<item> 1'* burger meals are 2 *$ 5 = $10 </item> <item> 1*\\$3 + 1*\\$3 = $6 </item> <item> 1*burger meals total = $12 </item> <think> assuming 1 * burger meals are equal to 1 * food items </think> <item> 6 * $2 = $12 </item> <item> 10 + $12 = $22 </item> <answer> savings = food items - burger meals = $12 - $10 = $2 </answe"
== base model, training step 25, gold answer 8000
Q: Mr. Wells has a garden of flowers with 50 rows. If each row has 400 flowers and Mr. Wells cuts 60% of the flowers, how many flowers are remaining in t...
  [accuracy 0, format 1] "<think> First, let's figure out the total number of flowers Mr. Wells has. </think> <answer> 50 x 400 = 20,000 flowers </answer>"
  [accuracy 0, format 1] '<think> Subtract 60% of total flowers </think> <answer> 40*50 - 0.6*50 = 1600 </answer>'
  [accuracy 0, format 1] '<think> Call us!</think> <answer> 400 </answer>'
```

At step 2 one answer copies "reasoning process here", the placeholder text of Table 1, into the think tags. The second has an answer with no number at all. The third opens new tags inside the answer, gets the prices wrong and ends with a saving of 2 dollars. The right one is 10.

The log cuts the question, so here is the rest. A burger meal costs 9.50 dollars and its three parts cost 11. A kid's meal costs 5 dollars and its parts cost 7. The family buys 4 burger meals and 2 kid's meals, so it saves $$4 \times (11 - 9.50) + 2 \times (7 - 5) = 10$$.

By step 25 the answers are short and tidy: a sentence of thinking, then an expression or a number. The format rule cannot tell real thinking from a copied placeholder, so a short well-formed answer is the cheapest way to earn one point.

This is the problem behind "equal-reward groups" in the table. Suppose all 8 answers to a question have the right shape and all 8 are wrong. Then they all get a reward of 1, and every advantage is 0. The group gives no reward signal; only the KL term still acts on it.

In steps 31 to 35, half of the groups had equal rewards. The log does not say how each of them looked. But accuracy was 0.031 and the format reward 0.944, so this case was very likely the common one.

By then most answers had the right shape and almost none were right, so the rewards had few differences to work with.

The table has one more surprise: a KL of 24.257 at step 1, against a median of 0.204. After a single optimiser step, the second mini-batch already had a very large KL. A few tokens whose probability fell far below the reference would explain it, but we saved only the mean, not the values of the tokens. The first AdamW step is the likely reason. It moves most weights by about a full learning rate, and in the TRL check one such step crushed a common first word.

The KL was back at 0.143 by step 2.

> [!PAPER] · §4.1 · page 15
> [![Section 4.1 of the paper: smaller models relying on the large-scale RL require enormous computational power and may not even achieve the performance of distillation; advancing further may require more powerful base models and larger-scale reinforcement learning](/img/papers/deepseek-r1/p8-small.png)](/img/papers/deepseek-r1/p8-small.png)
>
> **What it says:** "smaller models relying on the large-scale RL mentioned in this paper require enormous computational power and may not even achieve the performance of distillation". Going further "may still require more powerful base models and larger-scale reinforcement learning."
>
> **What it means:**
>
> The paper compares two ways to make a small model reason: RL on the small model itself, and distillation from a big one. For small models, it says, RL costs a lot and may still fall short. It does not say why, and it does not claim that RL can never find new behaviour.
>
> One plausible reason is easy to see in code. GRPO learns from the answers that score better than their group. If a model almost never writes a right answer, the accuracy rule gives almost no signal. Differences in format can still give positive advantages. Whether RL mostly sharpens what a model can already do, or also finds new things, is an open question ([Part 4](part-4-r1-zero-and-the-aha-moment.md#was-the-aha-moment-new) weighs the evidence). [Part 6](part-6-distillation.md#distillation-or-rl) shows the paper's own test on a 32B model.

Our plan was to try the base model first. If it earned almost no accuracy reward, we would switch to the instruction-tuned model. It earned almost none, and its held-out accuracy fell.

## The run: second try, the Instruct model

Qwen2.5-0.5B-Instruct has the same size, but it was fine-tuned to follow instructions and to explain its steps. That is a long way from R1-Zero's pure start, and we say so. It is closer to DeepSeek-R1, which starts RL from a fine-tuned model ([Part 5](part-5-the-r1-pipeline.md)).

Before training, its greedy answers were right 16.5% of the time, and 55% had the right shape:

```text
BEFORE training: accuracy 0.165  format 0.550  mean length 115.1 tokens  (90 s)
before: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
before: our format parser and an independent regular expression agree on 200 of 200 answers
```

Then 122 steps of our GRPO, the whole 80-minute budget. Here are the first steps and the last steps of the log:

```text
step    1  reward 0.500  acc 0.062  format 0.438  length  132.2  kl 1.16192  clipped 0.0395  memory 1.4 GB  43 s
step    2  reward 0.344  acc 0.062  format 0.281  length  158.5  kl 0.09710  clipped 0.0079  memory 1.4 GB  90 s
step    3  reward 0.406  acc 0.062  format 0.344  length  123.7  kl 0.13512  clipped 0.0134  memory 1.4 GB  134 s
step    4  reward 0.469  acc 0.000  format 0.469  length  183.0  kl 0.07868  clipped 0.0024  memory 1.4 GB  177 s
step    5  reward 0.625  acc 0.031  format 0.594  length  144.8  kl 0.08281  clipped 0.0026  memory 1.4 GB  223 s
step  118  reward 1.188  acc 0.281  format 0.906  length  165.5  kl 0.11107  clipped 0.0002  memory 1.1 GB  4672 s
step  119  reward 1.375  acc 0.406  format 0.969  length  141.3  kl 0.10981  clipped 0.0007  memory 1.1 GB  4705 s
step  120  reward 1.312  acc 0.344  format 0.969  length  158.0  kl 0.09827  clipped 0.0006  memory 1.1 GB  4745 s
step  121  reward 1.188  acc 0.281  format 0.906  length  158.6  kl 0.09319  clipped 0.0008  memory 1.1 GB  4787 s
step  122  reward 1.188  acc 0.344  format 0.844  length  187.2  kl 0.10839  clipped 0.0005  memory 1.1 GB  4829 s
```

And the 10-step windows:

```text
== instruct model: 122 steps in 80 minutes
steps    accuracy  format  length  KL      clipped  equal-reward groups  seconds per step     max RSS GB
  1- 10     0.041   0.656   114.7   0.217   0.0077                 0.23              40.2            1.4
 11- 20     0.075   0.966    78.9   0.120   0.0021                 0.42              36.4            1.4
 21- 30     0.131   0.931   125.3   0.088   0.0003                 0.20              40.4            1.5
 31- 40     0.113   0.944   117.3   0.106   0.0007                 0.42              35.7            1.5
 41- 50     0.338   0.953   133.5   0.109   0.0012                 0.33              39.6            1.5
 51- 60     0.206   0.950   140.2   0.103   0.0006                 0.33              40.3            1.4
 61- 70     0.122   0.963   108.3   0.143   0.0005                 0.47              41.5            1.2
 71- 80     0.259   0.972   124.6   0.121   0.0006                 0.28              38.1            1.1
 81- 90     0.297   0.959   148.0   0.122   0.0006                 0.28              41.6            1.1
 91-100     0.303   0.953   138.0   0.137   0.0008                 0.12              42.0            1.1
101-110     0.250   0.978   143.4   0.122   0.0002                 0.30              40.7            1.2
111-120     0.359   0.959   147.1   0.111   0.0004                 0.12              38.1            1.2
121-122     0.312   0.875   172.9   0.101   0.0006                 0.00              42.0            1.1
```

[![Terminal output of the Instruct run: evaluation before, 122 GRPO steps, evaluation after](/img/papers/deepseek-r1/r1_part8_train_instruct-run.png)](/img/papers/deepseek-r1/r1_part8_train_instruct-run.png)

{{FIG:p8_reward|The Instruct model run. Trailing 10-step averages: each of the first nine points averages the steps so far. The tables use separate windows, so their numbers differ. The format reward rises from below 0.5 to above 0.9 within about 15 steps. The accuracy reward rises from about 0.05 to about 0.3, and it moves a lot from step to step.}}

Three things happened. The format was learned first: the format reward was 0.656 in the first 10 steps and 0.966 in the next 10. The accuracy reward rose more slowly. It was 0.041 in the first 10 steps, 0.338 in steps 41 to 50, and 0.359 in steps 111 to 120. On the way it dipped as low as 0.122.

With only 4 questions per step, one step can show 0.000 and two steps later 0.250, so read the trend, not single steps. And the answers did not collapse. They dipped to about 79 tokens on average in steps 11 to 20, then grew back to about 140.

The held-out test confirms the trend on questions the model never trained on:

```text
AFTER training: accuracy 0.390  format 0.980  mean length 159.8 tokens  (92 s)
after: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
after: our format parser and an independent regular expression agree on 200 of 200 answers
```

{{FIG:p8_before_after|The 200 held-out GSM8K questions, greedy answers, before and after 122 steps of GRPO. Accuracy goes from 0.165 to 0.390, and the share of well-formed answers from 0.550 to 0.980.}}

Accuracy went from 16.5% to 39.0%: 33 right answers before, 78 after. 196 of the 200 answers now have the right shape.

This is accuracy under our rule, and the rule needs the answer tags. So part of the gain can be format, not maths. Held-out question 18 shows it: before training, the model worked out the right 7 dozen eggs, but never opened the answer tag, and got 0. After training it gave the same 7 in the tags and got 1. We did not measure how much of the gain is of this kind.

Is the gain more than luck?

### Is the gain larger than the noise?

Another 200 questions would give a slightly different score. How different? Each answer is right (1) or wrong (0). If the true accuracy is $$p$$, the squared distance from the mean is $$(1-p)^2$$ with probability $$p$$, and $$p^2$$ with probability $$1-p$$.

The average is $$p(1-p)^2 + (1-p)p^2 = p(1-p)$$. That is the variance of one answer. The mean of $$n$$ independent answers has a variance $$n$$ times smaller. For the gap between two scores from separate sets of questions, the two variances add up:

$$
\text{SE} = \sqrt{\frac{p_0(1-p_0)}{n} + \frac{p_1(1-p_1)}{n}}
$$

SE is the standard error, the typical size of the luck in the gap. $$p_0$$ is the accuracy before, $$p_1$$ the accuracy after, and $$n = 200$$. This is a textbook formula. For the Instruct model:

$$
\text{SE} = \sqrt{\frac{0.165 \times 0.835}{200} + \frac{0.39 \times 0.61}{200}} = \sqrt{0.000689 + 0.001190} = 0.0433
$$

The gap is 0.225, which would be 5.2 standard errors. But our two scores are not separate: both use the same 200 questions. The right formula looks at each question by itself. Its change is $$+1$$ if it became right, $$-1$$ if it became wrong, and 0 if nothing changed.

Let $$W$$ questions become right and $$F$$ become wrong. The changes add up to $$W - F$$, and their squares add up to $$W + F$$. Put both into the sample variance and divide by $$n$$ for the mean:

$$
\text{SE}_{\text{paired}} = \sqrt{\frac{W + F - (W-F)^2/n}{n\,(n-1)}}
$$

On the 40 questions with saved text, $$W = 9$$ and $$F = 4$$. That is a gain of 0.125 with a standard error of 0.089, which proves little alone. For all 200 we know only $$W - F = 45$$, because we did not save the other verdicts.

{{SCENE:ds_r8_flip|The 40 held-out questions with saved text, one tile each. A green tile is raised when the answer is right: 7 before training, 12 after. The third view shows only what changed. Nine tiles rise, because they became right, and four sink, because they became wrong. The gain of 5 hides 13 changes.}}

The saved ones still give limits. At least 4 questions became wrong. At most 30 did, because 33 were right before and 3 of those are known to have stayed right. So the standard error lies between 0.033 and 0.049, and the gap is 4.6 to 6.9 of them. Luck alone almost never gives that; 2 is a common line for "probably real".

For the base model the same count gives 2.3 to 3.6 standard errors for the fall from 0.10 to 0.04, so that evidence is weaker. All of this covers only the choice of questions. This is one run with one seed, and another seed could give another gain, so we do not claim a precise size.

{{FIG:sk8_two_runs|In short: the two runs on the 200 held-out questions, before and after training. Both models learned the format. Only the Instruct model also got more answers right.}}

> [!NOTE] Numbers from our first run
> An earlier version of this page reported a shorter run made with the bugs listed in the notes above. They were the extra padding token in the mask, the loose format and number rules, and the wrong clip count and KL average. The evaluation also had a repetition penalty of 1.1. Even the score of the untrained model changed, because the evaluation itself changed. Those numbers are not comparable with the ones here, and this page no longer uses them.

Here are four held-out questions, before and after. The text is cut at 500 characters:

```text
== held-out question 0, gold answer 18
Q: Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the rem...
  before [accuracy 1, format 1, 128 tokens] "<think> First, we need to calculate the total number of eggs laid by the ducks per day. Janet's ducks lay 16 eggs per day. She eats 3 eggs for breakfast every morning, and she bakes muffins for her friends every day, which means she eats 3 + 4 = 7 eggs for her friends. So, the total number of eggs laid per day is 16 - 7 = 9 eggs. </think> <answer> Janet makes $2 per fresh duck egg, so she makes 9 x $2 = $18 every day at the farmers' market. </answer>"
  after  [accuracy 0, format 1, 183 tokens] "<think> First, we need to calculate the total number of eggs laid by Janet's ducks per day. Since Janet's ducks lay 16 eggs per day, and she eats 3 eggs for breakfast every morning, she will eat 3 eggs every day. She also bakes 4 muffins every day, which means she will bake 4 eggs every day. So, the total number of eggs laid by her ducks every day is 3 + 4 = 7 eggs. \n\nNext, we need to calculate how much money Janet makes every day from selling the eggs. Since she sells the eggs at $2 per fresh d"
== held-out question 1, gold answer 3
Q: A robe takes 2 bolts of blue fiber and half that much white fiber.  How many bolts in total does it take?
  before [accuracy 1, format 1, 83 tokens] '<think> To find the total number of bolts needed, we need to add the number of blue and white bolts together. We know that the number of blue bolts is 2 and the number of white bolts is half of that, which is 2/2 = 1. So, the total number of bolts needed is 2 + 1 = 3. </think> <answer> 3 </answer>'
  after  [accuracy 1, format 1, 76 tokens] '<think> First, we need to identify the amount of blue and white fibers that each robe takes. According to the question, a robe takes 2 bolts of blue fiber and half that much white fiber. So, each robe takes 2 blue fibers and 2/2 = 1 white fiber. </think> <answer> 2 + 1 = 3 </answer>'
== held-out question 2, gold answer 70000
Q: Josh decides to try flipping a house.  He buys a house for $80,000 and then puts in $50,000 in repairs.  This increased the value of the house by 150%...
  before [accuracy 0, format 1, 36 tokens] '<think> To calculate the profit, we need to subtract the initial cost from the final value of the house. </think> <answer> $30,000 </answer>'
  after  [accuracy 1, format 1, 234 tokens] '<think> First, we need to calculate the total cost of the house. Josh spent $80,000 on the house and $50,000 on repairs, so the total cost was $80,000 + $50,000 = $130,000. Next, we need to calculate the increase in the value of the house. The increase in value was 150% of the original value, which means the increase was $80,000 * 1.5 = $120,000. The increase in value is $120,000, so the total increase in value is $120,000 + $80,000 = $200,000. The profit is the increase in value minus the cost '
== held-out question 3, gold answer 540
Q: James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  How many total meters does he run a week?
  before [accuracy 0, format 1, 76 tokens] '<think> To calculate the total distance James runs in a week, we need to multiply the number of sprints he runs each week by the distance he runs each sprint. So, 3 sprints * 60 meters per sprint = 180 meters per week. </think> <answer> James runs a total of 180 meters a week. </answer>'
  after  [accuracy 0, format 1, 63 tokens] '<think> First, we need to calculate the total distance James runs each sprint. Since he runs 60 meters each sprint and he runs 3 times a week, he runs 60 * 3 = 180 meters each week. </think> <answer> 180 meters </answer>'
```

Training did not fix every answer, and it broke some. Question 2 went from wrong to right: the trained model now works out the cost, the new value and the profit step by step. The text above is cut before its end, "$200,000 - $130,000 = $70,000". It mixes up two words on the way: 120,000 dollars is the increase, and 200,000 is the new value, not the "total increase".

Question 0 went the other way: right before, wrong after. Question 3 is wrong both times, with the same mistake (it multiplies only two of the three numbers).

A held-out accuracy is a count of such wins and losses. On the 200 questions, the wins were 45 more than the losses (78 right answers against 33). We saved the full text of the first 40 only: there, 9 answers became right and 4 became wrong.

### The KL stayed small

The windows table shows a mean KL between 0.088 and 0.217 in every window. That average hides one spike. The largest KL of a single step was at step 1:

```text
instruct model, largest KL of one step: 1.162 at step 1; median KL 0.112
```

Eq. 2 shows how one step could jump much higher. For one token, the term is $$x - \ln x - 1$$ with $$x = \pi_{ref}/\pi_\theta$$. If the model has made a token very unlikely that the reference still likes, $$x$$ is huge, and the term grows like $$x$$ itself. A token with $$\pi_\theta$$ 100 times smaller than $$\pi_{ref}$$ costs $$100 - \ln 100 - 1 = 94.4$$. A few such tokens are enough to lift the mean of a whole step.

Our first Instruct run had such a step, with a mean KL far above every other step. The fixed runs have one too, at step 1. In the base run it is 24.257, as we saw above. In the Instruct run it is smaller, 1.162, but still 10 times the median and 4 times the next largest step. So such spikes are not only a product of the old padding bug.

In both fixed runs the largest KL came at step 1, which fits the large first step of AdamW. We did not test that with a warm-up, so it stays a likely cause.

### What did not happen: no Figure 3

> [!PAPER] · Figure 3 · page 8
> [![Figure 3 of the paper: the average length per response of DeepSeek-R1-Zero during training rises from a few hundred tokens to about 10,000 tokens over 8,000 steps](/img/papers/deepseek-r1/p8-fig3.png)](/img/papers/deepseek-r1/p8-fig3.png)
>
> **What it says:** "DeepSeek-R1-Zero naturally learns to solve reasoning tasks with more thinking time."
>
> **What it means:**
>
> Over about 8,000 steps, R1-Zero's answers grow from a few hundred tokens to nearly 10,000. Nobody asked for longer answers. The authors read this as the model learning to think longer because it helps. The curve alone cannot prove that, and the loss may add to it. With the same negative advantage and ratios and no clipping, a longer answer gets a smaller penalty for each token.
>
> This is the curve everyone wants to reproduce. [Part 4](part-4-r1-zero-and-the-aha-moment.md#the-self-evolution-process) reads it in detail.

> [!PAPER] · §2.2.4 · page 8
> [![Section 2.2.4: the computation ranges from generating hundreds to thousands of reasoning tokens, allowing the model to explore and refine its thought processes in greater depth](/img/papers/deepseek-r1/p8-thinking.png)](/img/papers/deepseek-r1/p8-thinking.png)
>
> **What it says:** the thinking "ranges from generating hundreds to thousands of reasoning tokens".
>
> **What it means:**
>
> The longer answers are not padding. They hold checks, second attempts and a change of plan when the first plan fails. That is the behaviour the paper calls self-evolution.
>
> Why would length grow at all? Here is a likely story. The model sometimes solves harder problems by thinking longer. The length limit leaves room for that. And training runs long enough for a slow drift to add up. The paper shows the curve; it does not test which of these conditions are needed.

{{FIG:p8_length|Answer length in the Instruct model run, as trailing 10-step averages again, not the windows of the table. It dips to about 80 tokens around step 15, then climbs back to between about 125 and 150 tokens.}}

Our answers did get somewhat longer. On the held-out questions the mean went from 115 tokens before training to 160 after. During training, the mean of the first 10-step window of the table was 115. After a dip in steps 11 to 20, it stayed between 138 and 148 from step 81 to step 120.

On the held-out questions, answered greedily, that is a rise of 39%. Figure 3 counts sampled training answers. The fair match is our training windows: 114.7 tokens in the first 10 steps and 147.1 in steps 111 to 120, a rise of 28%. Neither is near the twenty-fold growth of Figure 3. We cannot tell from one run why it happened. Longer answers may simply carry more of the arithmetic written out.

Our setting is far from R1-Zero's in every way the box above lists, so we did not expect a Figure 3. Our limit is 300 new tokens. That is about 3% of the mean length at the end of Figure 3. The last mean in the later version is near 13,650 tokens, and our limit is about 2% of that. So a long answer is cut off and earns nothing.

We ran 122 rollouts with 244 optimiser steps. R1-Zero ran 650 rollouts with 10,400 optimiser steps. And GSM8K problems need only a few arithmetic steps. These are differences, not a tested explanation: we did not run the experiment that would separate them.

We did not see an aha moment either. In the saved answers, the 0.5B model writes simple, linear arithmetic, and the word "Wait" never appears. But we saved only 56 of the 3,904 training answers of this run, and 80 of the 400 held-out ones. So we cannot say that it never happened.

We did reproduce the first part of the story. Rules alone, with no example of good reasoning, taught the model the format in about 15 steps. They also raised its tagged-answer accuracy on new questions.

### What the laptop could and could not do

The run used an Apple laptop with 64 GB of memory, through PyTorch's `mps` device. The policy and the frozen reference each hold one float32 number for each of the 494 million weights, about 2 GB for each model. AdamW keeps two more for each trained weight, $$m$$ and $$v$$, about 4 GB together.

Our first run did not get far. After about 30 steps its steps slowed down sharply, because the process kept growing until the machine started to swap. Every step writes answers of a different length, so the `mps` allocator keeps freed blocks of many sizes and the cache grows.

The fix is two lines in `free_memory`: drop the step's tensors, collect garbage and call `torch.mps.empty_cache()` after every step. The resident size that `psutil` reports does not see `mps` buffers: it stayed near 1.5 GB. So a small script, `r1_part8_memwatch.py`, read the process footprint once a minute. That is the number Activity Monitor shows:

```text
minute   0.0  after step    2  footprint  30.0 GB
minute   1.0  after step    4  footprint  22.0 GB
minute   2.0  after step    5  footprint  27.0 GB
minute  40.1  after step   64  footprint  27.0 GB
minute  77.1  after step  120  footprint  26.0 GB
minute  78.1  after step  121  footprint  29.0 GB
minute  79.1  after step  122  footprint  29.0 GB
```

Over the 80 readings of the fixed run, the footprint stayed between 20 and 34 GB, with no upward trend. It moves from reading to reading because a reading can land anywhere inside a step. The logits of 8 answers, with 151,936 scores at each position, take a lot of memory while they exist. The step time stayed flat too, as the seconds-per-step column of the windows table shows. So the run used its whole 80 minutes for 122 steps instead of stalling.

Generation is the slow part of RL. Each of our rollouts writes 32 answers of up to 300 tokens before the model can learn anything, and then takes 2 optimiser steps. In the later paper, each R1-Zero rollout wrote 8,192 answers of up to 32,768 tokens (65,536 after step 8,200). Then it took 16 optimiser steps.

Compare the most tokens one rollout may write: $$8{,}192 \times 32{,}768$$ against $$32 \times 300$$, almost 28,000 times more. After step 8,200 the limit doubles, and so does this number. That is a ratio of maximum rollout budgets, not of tokens actually written per optimiser step. Our run had 122 rollouts and 244 optimiser steps. The method is the same; the scale is not.

{{FIG:rk8_scale|In short: our run next to R1-Zero's, with the bars of each pair drawn to scale. The number of rollouts is the closest pair. In optimiser steps, answers for each rollout and the token limit, our bar is a thin line. The bar for 32 is drawn a little too wide, or you would not see it. The token limit of R1-Zero is the one before step 8,200; after that it was 65,536.}}

## Method 2: the same recipe with TRL

TRL's `GRPOTrainer` does every step of our loop: sampling, rewards, advantages, the loss and the optimiser. We give it the same template and the same two rules. The learning rate, $$\varepsilon$$, $$\beta$$ and G are the same too. We run it for 4 steps only, to show the route. It is a demonstration, not a copy of our run. Each TRL step here uses 2 questions, not 4, and takes one optimiser step, not two.

```python
def accuracy(completions, gold, **kw):               # TRL passes the dataset columns (here: gold) as keyword arguments
    return [accuracy_reward(full_completion(c), g) for c, g in zip(completions, gold)]   # put the prefilled tag back


def fmt(completions, **kw):
    return [format_reward(full_completion(c)) for c in completions]


with common.heavy('part8'):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    name = 'Qwen/Qwen2.5-0.5B-Instruct'
    train, _ = load_gsm8k()
    ds = Dataset.from_list([dict(prompt=make_prompt(q['question']), gold=q['gold']) for q in train[:64]])
    args = GRPOConfig(
        output_dir=tempfile.mkdtemp(), max_steps=4, learning_rate=3e-6, lr_scheduler_type='constant', loss_type='grpo', beta=0.04, epsilon=0.2,
        use_bias_correction_kl=False,                           # the KL of R1's Eq. 2, as in our package
        num_generations=8, per_device_train_batch_size=16,      # 16 completions per step = 2 questions x G = 8
        max_completion_length=300, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
        generation_kwargs=dict(stop_strings=['</answer>']),      # stop where our sampler stops
        logging_steps=1, report_to='none',
        bf16=False, save_strategy='no', seed=0)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(name)
    model.generate = functools.partial(model.generate, tokenizer=tok)   # generate() needs the tokenizer for a stop string
    trainer = GRPOTrainer(model=model, reward_funcs=[accuracy, fmt], args=args, train_dataset=ds,
                          processing_class=tok)
    t = common.timer()
    trainer.train()
```

TRL passes the extra columns of the dataset, here `gold`, to every reward function as keyword arguments. The reward functions put the prefilled `<think>` back in front, as `sample_group` does.

Three settings matter. `lr_scheduler_type='constant'` keeps the learning rate fixed, as in our loop. `use_bias_correction_kl=False` gives the KL of Eq. 2, as the loss check on the page before showed. And generation must stop at `</answer>`, as ours does. TRL passes `generation_kwargs` to `transformers`, but a stop string also needs the tokenizer, which TRL does not pass. So we bind the tokenizer to `model.generate` with `functools.partial`.

Without the stop string, TRL would keep sampling after `</answer>`. Those extra tokens would enter its loss, its KL and its lengths. The rewards would read them too: more text after the tag fails the format check, and a second answer could replace the first.

Our loop also sets AdamW's $$\beta_2$$ to 0.99, and this script leaves it at the default, 0.999. Add `adam_beta2=0.99` to match it.

With the stop string, one small difference in the tokens is left. After a stop on `</answer>`, TRL's mask keeps the first padding token. For Qwen, padding is the end-of-text token, and TRL reads it as a sampled end. Our `completion_lengths` leaves it out. So TRL's `completions/mean_length` counts one token more for each answer that stopped on `</answer>` and has padding after it. The longest answer of a batch has no padding, so it gains none.

TRL logs the same quantities as our loop:

```text
step 1: reward 0.8125  rewards/accuracy/mean 0.0625  rewards/fmt/mean 0.75  completions/mean_length 109.7  kl -8.389e-09  clip_ratio/region_mean 0  frac_reward_zero_std 0
step 2: reward 0.6875  rewards/accuracy/mean 0.0625  rewards/fmt/mean 0.625  completions/mean_length 175.8  kl 0.01768  clip_ratio/region_mean 0  frac_reward_zero_std 0
step 3: reward 1  rewards/accuracy/mean 0.0625  rewards/fmt/mean 0.9375  completions/mean_length 138.1  kl 0.05312  clip_ratio/region_mean 0  frac_reward_zero_std 0
step 4: reward 1.438  rewards/accuracy/mean 0.5  rewards/fmt/mean 0.9375  completions/mean_length 142.3  kl 0.05238  clip_ratio/region_mean 0  frac_reward_zero_std 0
4 steps in 96 s on mps
```

Four steps of 2 questions prove nothing about learning, and we do not read the rewards as a trend. The KL at step 1 is a tiny negative number, though Eq. 2 is never negative. That is rounding: the two models are still equal there, and the computer subtracts numbers that are almost the same.

One more column is worth a look. `clip_ratio/region_mean` is 0 at every step. Here TRL takes one optimiser step per batch of answers, so the ratio is exactly 1, as Step 4 of the page before predicts.

The library is the right tool for real work: it adds vLLM for fast sampling, many GPUs and many loss variants. Our package is the right tool to see what happens inside. The check on the page before shows that, on the same tensors, they compute the same loss.

## Run it yourself

The code needs Python 3.11 or newer (we used 3.12), `torch`, `transformers` and `datasets`, plus `psutil` for the log and `trl` for the checks. The training script also calls `math-verify` in its evaluation. Our versions are `torch` 2.14.1, `transformers` 5.18.0, `trl` 1.18.2 and `math-verify` 0.9.0. The TRL check calls an internal method, so another TRL version can break it. We ran it on a Mac with 64 GB of memory.

The script chooses `mps` or the processor; for an NVIDIA card, change its `dev` line to `'cuda'`. We have not tested that.

Each script writes its results into the folder `results/` and replaces the files of our runs there. Copy that folder first if you want to keep ours. The Instruct training script also replaces the model and the tokenizer in `~/.cache/minir1/part8-instruct`. Copy that folder too if you want to keep an earlier model.

```bash
git clone https://github.com/ishwar6/ishwar-books
cd ishwar-books/code/papers/deepseek-r1
python r1_part8_probe.py              # the plain template: do the models earn any reward before training?
python r1_part8_probe.py prefill      # the same with the prefilled <think>
python r1_part8_maths.py              # every function against its equation, and the slopes against small moves
python r1_part8_check.py              # the equations on small numbers, and our loss against TRL
python r1_part8_ratio.py              # which tokens make the loss of that check so large
python r1_part8_train.py Qwen/Qwen2.5-0.5B-Instruct 400 80   # before eval, 80 minutes of GRPO, after eval
python r1_part8_train.py Qwen/Qwen2.5-0.5B 400 20            # the base model, 20 minutes
pgrep -f r1_part8_train.py                   # optional, in a second terminal: the process number of the training
python r1_part8_memwatch.py 12345 instruct   # put that number in place of 12345: memory once a minute
python r1_part8_trl.py                # Method 2: 4 steps of TRL's GRPOTrainer
python r1_part8_stats.py              # the 10-step windows of the logs
```

Some good next experiments:

- Give the format reward a weight of 0.5, so a right answer counts more than a tidy one. Does the base model learn more?
- Raise the limit to 1,000 tokens and train on harder questions, such as MATH, to give length a reason to grow.
- Set `minibatches` to 1 and check that the share of clipped tokens drops to 0, as Step 4 predicts.
- Start with a small learning rate and raise it over the first 10 steps. Does the KL at step 1 stay small?

> [!TAKEAWAYS] Key takeaways
> - The loop is short: sample a group for each question, score it, compare inside the group, then take two optimiser steps on mini-batches.
> - The first step of AdamW moves most weights by about a full learning rate, almost whatever the size of the gradient. Gradient clipping hardly changes that. In both runs the largest KL came at step 1.
> - In 35 steps, the 0.5B base model improved its format: 35.5% to 98.5% on held-out questions. But its accuracy fell from 10% to 4%, as its answers shrank to short, tidy guesses.
> - In 122 steps and 80 minutes on a laptop, the 0.5B Instruct model went from 16.5% to 39.0% on 200 held-out GSM8K questions. Its well-formed answers went from 55% to 98%. The gap is at least 4.6 standard errors, but this is one run with one seed, and part of it can be format.
> - Answers grew by 28% in training and 39% on held-out questions, not twenty-fold, and the saved answers show no aha moment. With a 300-token limit, 122 steps and easy problems, this run cannot tell us what Figure 3 needs.

This is the last page of the series. The [interactive demo](/papers/deepseek-r1/demo) plays through this run step by step.

Next: go back to [the big idea](part-1-the-big-idea.md) with the code in mind, or read how [the later DeepSeek models](/writings/deepseek-distilling-r1-its-cost-and-what-came-after/#after-r1-thinking-modes-bigger-rl-and-distillation-again) changed the recipe.

## The paper and the code

[The paper, version 1 (January 2025)](https://arxiv.org/abs/2501.12948v1) · [the later version](https://arxiv.org/abs/2501.12948v2) · [Official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [Our scripts and the minir1 package](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)

