---
title: "Practice Tasks for Agents: 85,267 Small Exams"
description: "Where did DeepSeek find 85,267 practice tasks? And how does a machine throw out easy questions and broken coding exercises?"
part: 9
covers: "§3.2.3, Table 1: search, code and code interpreter agents"
date: 2027-01-01
tags: [deepseek, agents, reinforcement-learning, swe-bench, llm]
---

A driving school needs two things. It needs roads to practise on, and an examiner who can say "passed" or "failed". With good roads and a careless examiner, people learn bad driving and get a licence for it.

[Part 8](part-8-thinking-with-tools.md) got the model ready to practise with tools. Now it needs roads and examiners: thousands of tasks, each with a check that runs without a human.

There are two different checks on this page. Keep them apart:

- **Before practice, we check the exercise.** Is the question fair, and can we recognise a right answer?
- **During practice, we check the model's answer.** Did it solve the exercise?

## Real tools, collected questions {§3.2.3}

> [!PAPER] · §3.2.3 · page 10
> [![Real tools, but prompts from the Internet or made by a model](/img/papers/deepseek-v32/p9-real-and-made.png)](/img/papers/deepseek-v32/p9-real-and-made.png)
>
> **What it says:** For search, code and code interpretation "we employ real-world tools". The prompts are "either extracted from Internet sources or synthetically generated, rather than obtained from actual user interactions".
>
> **What it means:**
>
> The **environment** is the place where the model works, with its tools. The **prompt** is the question. Each of the two can be real or made up. The examiner is the third thing that a task needs.
>
> The last words are an honest limit. The questions were not collected from real use of the product. They were found on the Internet or written by a model.

> [!PAPER] · Table 1 · page 10
> [![Table 1: number of tasks, environment and prompt source for four agents](/img/papers/deepseek-v32/p9-table1.png)](/img/papers/deepseek-v32/p9-table1.png)
>
> **What it says:** Code agent 24667, search agent 50275, general agent 4417, code interpreter 5908.
>
> **What it means:**
>
> Add them up: $$24{,}667 + 50{,}275 + 4{,}417 + 5{,}908 = 85{,}267$$. This is the "85,000 complex prompts" of the introduction.
>
> Only one row is made up on both sides: the general agent. It is the smallest pile, 5.2% of all tasks. It is also the one that the paper explains most, and the [next page](v32-trip-planning-task.md) builds one.

{{FIG:tasks|More than half of the tasks are web search. This counts tasks. The paper does not say how often each kind was practised.}}

Now take the piles one by one. In each, look for the same thing: **who is the examiner, and how are bad tasks thrown out?**

## Search: a question that everybody missed

> [!PAPER] · §3.2.3, Search Agent · page 10
> [![The pipeline that makes search questions](/img/papers/deepseek-v32/p9-search.png)](/img/papers/deepseek-v32/p9-search.png)
>
> **What it says:** They start from "long-tail entities". In the end they keep "only samples where the ground-truth is correct and all candidates are verifiably incorrect".
>
> **What it means:**
>
> A "long-tail entity" is a thing that few pages mention: a small museum, a forgotten engineer. The model probably cannot answer from memory, so it is pushed to search. "Ground truth" is the answer that the question writer wrote down.

Say that the rare thing is the teapot museum in a village called Oldbrook. (We invent this example.)

1. **Write.** One agent explores the museum with a search tool and writes: "In which year did the founder of the Oldbrook teapot museum sell his bakery?" It also writes the answer, 1931.
2. **Try.** Several other agents answer. They differ on purpose: other versions of the model, other instructions.
3. **Check.** One more agent does its own searches, several times. It checks the written answer and every try. Is 1931 right? Is every try wrong?
4. **Keep or throw away.** Only "right answer, all tries wrong" stays.

{{FIG:rk9_search|The question stays only if its own answer is right and every try is wrong.}}

### Why must all the tries be wrong?

It sounds upside down. Why not keep the questions that the agents can solve?

Because this is a filter for difficulty. Take a question whose written answer is right. Say that four agents try it, and each fails half of the time. (The paper does not give the number of tries.) It stays only if all four fail:

$$
0.5 \times 0.5 \times 0.5 \times 0.5 = 6.3\%
$$

In general, let one try solve it with chance $$p$$, and let there be $$m$$ tries that do not influence each other:

$$
P(\text{all fail}) = (1-p)^m
$$

If the agents are not equally good, each has its own $$p$$, and we multiply their own chances to fail. For $$m = 4$$ equal tries:

| One try solves it | The question stays |
|---|---|
| 50 of 100 times | $$0.5^4 = 6.3\%$$ |
| 10 of 100 times | $$0.9^4 = 65.6\%$$ |
| 1 of 100 times | $$0.99^4 = 96.1\%$$ |

Send 100 questions of each kind through the filter:

{{SCENE:ds_v32_gates|A wall of 100 questions passes four gates. Each gate is one agent, and a question that it solves falls to the floor. If one try solves a question half of the time, 50, 25, 13 and then 6 are left. Pick harder questions and watch the wall stay whole. We assume four independent tries and right written answers.}}

So easy questions almost vanish and hard ones stay. If every try gets the same total reward, no try is better than its group. Then the reward cannot show which try to copy.

But there is a trap. Say that the written answer is **wrong**, and we only compare each try with it. Then every good try is marked wrong. If no try repeats the wrong answer, the question looks very hard. That is why the rule has two halves. The checker must first confirm the answer itself, with its own searches.

> [!PAPER] · §3.2.3, Search Agent · page 10
> [![Helpful questions are scored by a model with rubrics](/img/papers/deepseek-v32/p9-rubrics.png)](/img/papers/deepseek-v32/p9-rubrics.png)
>
> **What it says:** They add "filtered instances from our existing helpful RL datasets, for which the search tool provides measurable benefits", and "employ a generative reward model to score responses" with rubrics.
>
> **What it means:**
>
> Real people also ask "help me choose a teapot", and that has no single right answer. For such questions the examiner is another model. It gets a **rubric**, a list of what a good answer must do. For a family that drinks tea together, our list could be:
>
> - Does it say how much tea the pot holds?
> - Does it think of the family's needs?
> - Does it give reasons for its choice?
>
> So the search pile has two kinds of question: facts with one right answer, and advice that a judge scores with a checklist. The rule "all tries wrong" belongs to the facts only.

## Code: the tests are the examiner

> [!PAPER] · §3.2.3, Code Agent · page 11
> [![Code tasks come from millions of issue and pull request pairs](/img/papers/deepseek-v32/p9-code.png)](/img/papers/deepseek-v32/p9-code.png)
>
> **What it says:** They mine "millions of issue-Pull Request (PR) pairs from GitHub". Each entry needs "a reasonable issue description, a correlated gold patch, and a test patch".
>
> **What it means:**
>
> On GitHub, an **issue** is a report such as "the total is below zero". A **pull request** is a proposed change that repairs it. Together they make an exercise with its solution.
>
> The change is split in two. The **gold patch** is the reference repair that belongs to the issue. The **test patch** brings the tests that check it. The paper does not say which tests the model may see while it practises.
>
> Before anyone can repair a program, someone must get it to run. An agent does this. It installs packages, solves version problems, and runs the tests.

When is such an environment good? Two counts decide.

> [!PAPER] · §3.2.3, Code Agent · page 11
> [![The rule with F2P and P2F](/img/papers/deepseek-v32/p9-f2p.png)](/img/papers/deepseek-v32/p9-f2p.png)
>
> **What it says:** The gold patch must give "a non-zero count of false-to-positive (F2P) test cases (indicating the issue is fixed) and a zero count of pass-to-fail (P2F) test cases (indicating no regressions)".
>
> **What it means:**
>
> This checks the exercise, with the reference repair. The order matters:
>
> 1. Take the old code with the bug, and add the **new tests**.
> 2. Run all tests.
> 3. Add the gold patch, and run the same tests again.
>
> At least one test must go from failing to passing, or the patch repaired nothing that we can see. No test may go from passing to failing, or the patch broke something.

> [!NOTE] A small slip in the words
> The paper writes "false-to-positive". The usual meaning of F2P is **fail-to-pass**. The [SWE-bench paper](https://arxiv.org/abs/2310.06770), which made the term common, speaks of a test whose "status changes from a fail to pass (henceforth referred to as fail-to-pass test)". Both papers use the same idea. Their full recipes are not the same.

### Watch the rule work

We made a tiny shop with a bug. It takes the coupon off the sum, so a big coupon gives a total below zero. Then we wrote two patches:

```python
    return max(0, sum(prices) - coupon)          # the gold patch
    return 0 if coupon else sum(prices)          # the bad patch
```

[![Terminal: three tests before and after two patches, the counts F2P and P2F, and the JUnit XML](/img/papers/deepseek-v32/v32_part9_junit-run.png)](/img/papers/deepseek-v32/v32_part9_junit-run.png)

| | sum 3, coupon 5 | sum 10, coupon 4 |
|---|---|---|
| the old code | 3 - 5 = **-2**, wrong | 6, right |
| the gold patch | 0, right | 6, right |
| the bad patch | 0, right | **0**, wrong |

Both patches pass the new test. But the bad one gives everything away for free as soon as there is a coupon.

{{FIG:rk9_tests|Both patches turn the new test green. Only the count of broken tests shows which one is bad.}}

The judge needs only three lines:

```python
    f2p = [t for t in before if before[t] == 'fail' and after[t] == 'pass']
    p2f = [t for t in before if before[t] == 'pass' and after[t] != 'pass']
    return f2p, p2f, len(f2p) > 0 and len(p2f) == 0
```

The lower half of the picture is **JUnit XML**. JUnit is an old test tool for Java, and its report format became a common language. We used Python's pytest, and it writes the same form. So one program can read the results of Python, Java, Go or PHP tests. That is why the paper names the format. A reader must also notice tests that were skipped: they have not passed.

So our judge also rejects a patch if an old test passed before and is skipped now. The paper does not say what it does with skipped tests.

Later the **model** writes its own patch for the issue. Then all the tests that the gold patch repaired should pass, and no old test may break. The paper does not spell out this second check.

> [!WARNING] A common mistake
> "All tests pass, so the bug is fixed." Not if the same tests also passed **before** the patch. Then no test shows the bug. This is why F2P must be more than zero.

The paper says that this made "tens of thousands" of environments. Table 1 lists 24,667 code tasks.

## Code interpreter: think with a calculator

> [!PAPER] · §3.2.3, Code Interpreter Agent · page 11
> [![The code interpreter tasks use a Jupyter Notebook](/img/papers/deepseek-v32/p9-jupyter.png)](/img/papers/deepseek-v32/p9-jupyter.png)
>
> **What it says:** "We utilize Jupyter Notebook as a code interpreter to address complex reasoning tasks." The problems span "mathematics, logic, and data science", "each requiring the model to leverage code execution capabilities".
>
> **What it means:**
>
> Here code is not the goal. It is a pocket calculator for thinking. A question may be: "How many positive whole numbers below one million can be divided by 7 or by 11?" You can reason for a page, or write one line:
>
> `sum(n % 7 == 0 or n % 11 == 0 for n in range(1, 1_000_000))`
>
> The answer is 220,779. A number such as 77 fits both, and is counted once.
>
> A notebook remembers its variables from one step to the next. So the model can load data once, look at it, and ask again. The paper does not say exactly how these answers are checked.

## Three examiners side by side

| Pile | Before practice: which tasks stay? | During practice: who checks the answer? |
|---|---|---|
| Search, facts | the answer is right and every try is wrong | a fixed rule, probably a comparison with the stored answer |
| Search, advice | older helpful questions where the search tool measurably helps | a model with a rubric |
| Code | F2P above 0 and P2F = 0 for the gold patch | a fixed rule, probably the tests |
| Code interpreter | not stated | a fixed rule, not described |

For reasoning and agent tasks, §3 names a "rule-based outcome reward", a length penalty and a reward for keeping to one language. It does not describe the rule for facts, code or the code interpreter. "Probably" marks our own reading.

## Try it yourself

The prices add up to 3, the coupon is 5, and the right total is 0. A programmer offers this repair:

```python
return abs(sum(prices) - coupon)          # abs takes away the minus sign
```

What does it return? Does the new test pass? The two old tests still pass. So what are F2P and P2F, and do we keep the exercise?

<details><summary>What happens</summary>

It returns 2, not 0. So the new test still fails: F2P = 0. The old tests still pass: P2F = 0. The exercise is rejected, because nothing was repaired. To see it run, change the line that starts with `GOLD =` in `v32_part9_junit.py` to this, and start the script:

```python
GOLD = BEFORE.replace('return sum(prices) - coupon', 'return abs(sum(prices) - coupon)')
```

</details>

## Check yourself

<details><summary>How many practice tasks are there, and which pile is the largest?</summary>

85,267 tasks. Search is the largest, with 50,275, or 59%.

</details>

<details><summary>Why can a wrong stored answer look like a very hard question?</summary>

If tries are only compared with the stored answer, every correct try is marked as a failure. If no try repeats the wrong answer, nobody seems to solve it. An independent check of the answer can find this.

</details>

<details><summary>A patch gives F2P = 2 and P2F = 1. Keep it?</summary>

No. Two tests were repaired, but one that passed before is now broken.

</details>

<details><summary>Why must we run the new test on the old code too?</summary>

To see it fail there. If it already passes before the patch, it does not show the bug. Perhaps it runs the faulty line but checks too little: "the total is 0 or less" is also true for -2.

</details>

> [!TAKEAWAYS]
> - A practice task is an environment, a prompt and an examiner that needs no human.
> - Table 1 adds up to 85,267 tasks: 59.0% search, 28.9% code, 6.9% code interpreter and 5.2% general.
> - A search question about facts stays only if its answer is confirmed and every test try is wrong.
> - With four independent tries, each with a 50% chance of success, a question stays in only 6.3% of cases.
> - A code task stays only if the gold patch repairs at least one test and breaks none.
> - The prompts come from the Internet or from a model. None was collected from real use of the product.

## The page on one map

{{MAP:part-9-practice-tasks-for-agents}}

Search and code use real tools. In the last pile the tools are made up too, although the data may come from the Internet. The next page builds such a world.

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

<!--PAGE
slug: v32-trip-planning-task
title: "The Trip-Planning Task: Hard to Solve, Easy to Check"
description: "The paper's full example of an invented task, and a working miniature of it: a city database, tools, a solution and a checker."
covers: "§3.2.3, General Agent, the trip-planning example"
-->

Imagine a lock and a huge bunch of keys. To find the right key, you may have to try very many. To check one key, you turn it once.

The best practice tasks are like this lock. The student must work hard, and the examiner is done at once. This page shows how DeepSeek makes such locks by machine, and then we build one.

## An agent that builds worlds {§3.2.3}

> [!PAPER] · §3.2.3, General Agent · page 11
> [![1,827 environments, hard to solve but easy to verify](/img/papers/deepseek-v32/p9-general.png)](/img/papers/deepseek-v32/p9-general.png)
>
> **What it says:** An agent "synthesizes 1,827 task-oriented environments. These tasks are hard to solve but easy to verify."
>
> **What it means:**
>
> [Search and code](part-9-practice-tasks-for-agents.md) borrow a real world. For other jobs, such as booking hotels, a real website is a bad place to practise a thousand times. So they let a model build small worlds, each with its own data and tools. Then they control the data, the rules and the checks.
>
> There are 4,417 tasks in 1,827 worlds, so about 2.4 tasks for each.

> [!PAPER] · §3.2.3, General Agent · page 11
> [![The three steps of the workflow](/img/papers/deepseek-v32/p9-steps.png)](/img/papers/deepseek-v32/p9-steps.png)
>
> **What it says:** The agent stores data "in the sandbox database", then "synthesizes a set of task-specific tools". The solution function "cannot call other functions or directly access the database". Then the agent "iteratively increases the difficulty".
>
> **What it means:**
>
> Step 1 makes the world. Step 2 makes the doors into it. Step 3 writes the exam, and it writes three things together: the task, one worked solution, and a checker.
>
> Why may the solution use only the tools? Because the student will have only the tools. If the builder's own solution looks into the database, the task may be impossible from outside. A right solution that stays on the tools proves that the exam can be passed. The checker must be right too: a faulty one can accept a wrong solution.

{{FIG:steps|The solution and the checker test each other. If they disagree, one of them is repaired. If they agree, the task may grow harder.}}

The order matters. They begin with a simple task and get it to work. Then they make it harder again and again, and each time they update the solution and the checker. Adding one rule at a time, as we do below, is one way. If a new rule needs a new look-up, the agent writes a new tool.

## The example from the paper

> [!PAPER] · An Example of Synthesized Task · page 12
> [![The whole trip-planning task with the result format and the table of 15 tools](/img/papers/deepseek-v32/p9-trip.png)](/img/papers/deepseek-v32/p9-trip.png)
>
> **What it says:** "I'm planning a three-day trip starting from Hangzhou", with no repeated "cities, hotels, attractions, or restaurants". The rules for day 2 depend on the price of the hotel. Below are the answer form and 15 tools.
>
> **What it means:**
>
> Read it as an examiner. Each wish can be checked with a look-up: is this hotel in this city, is this rating at least 4.0? The form is strict, so a program can read the answer.
>
> Now read it as a student. You see no prices. You can list the hotels of a city with `get_all_hotels_by_city`, and look up the promising ones with `get_infos_by_hotel`. Then do the same for restaurants and sights, until you have a valid plan. And if the new hotel of day 2 is in another price range, the other rules of that day change too.

The rules of day 2 are easier as a table:

| Hotel on day 2 (CNY a night) | Both meals together | Ratings of the restaurants | Ticket |
|---|---|---|---|
| 800 or more | under 350 | both at least 4.0 | under 120 |
| 500 to 800 | no limit | at least one 4.0 | under 180 |
| 200 to 500 | no limit | at least one 3.2 | no limit |

CNY is the Chinese yuan. The table also shows what human exam writers know well: **words leave gaps**. Which row has a hotel at exactly 500? What about a hotel for 150? A checker must decide. Ours counts 500 and 800 in the higher row, and has no rule below 200.

## Build it: a small country on a laptop

We followed the three steps, but our world is smaller and we built it by hand:

| | The paper's example | Our miniature |
|---|---|---|
| Who built it | an agent | we did |
| Data | not shown | 5 real cities with 20 hotels, 30 restaurants and 20 sights, all invented |
| Tools | 15 | 10 of them, with the same names |
| Start | "starting from Hangzhou" | left open: any city can be first |
| Limit for the whole trip | none | 1,900 CNY, our own rule |
| Reference solution | a Python function, written by the agent | a Python function, written by us |

- **The database** is SQLite, a small real database. We left out transport, weather, city facts and the submit button, because no rule needs them.
- **The solution** gets the tools and the trip limit. It has its own copy of the rules, written a second time. So a slip in one copy can show up as a disagreement.
- **The checker** reads the database itself and returns a list of broken rules.

The heart of the checker is the table above:

```python
def day2_ok(hotel, lunch, dinner, ticket, r1, r2):
    """The budget rules of the paper's example for day 2. 800 counts as luxury, 500 as mid-range."""
    if hotel >= 800:
        return lunch + dinner < 350 and r1 >= 4.0 and r2 >= 4.0 and ticket < 120
    if hotel >= 500:
        return max(r1, r2) >= 4.0 and ticket < 180
    if hotel >= 200:
        return max(r1, r2) >= 3.2
    return True                                             # the paper gives no rule below 200 CNY
```

`max(r1, r2)` takes the better of the two ratings, because one good restaurant is enough there. Now read the function with a hotel for 900, meals for 200 and 150, a ticket for 100, and two ratings of 4.5. The first `if` is true. The meals cost exactly 350, and 350 is not under 350. So the function returns `False`.

Then we let the task grow in three versions. Version 1 asks for the right city and no repeats. Version 2 adds the day-2 rules. Version 3 adds a rule of our own: the whole trip may cost at most 1,900 CNY.

[![Terminal: right plans in three versions, the solution's tool calls, guessing against checking, and wrong plans](/img/papers/deepseek-v32/v32_part9_trip-run.png)](/img/papers/deepseek-v32/v32_part9_trip-run.png)

### How many plans are there?

Count one day in one city. There are 4 hotels, 6 choices for lunch, 5 for dinner (not the same place), and 4 sights:

$$
4 \times 6 \times 5 \times 4 = 480
$$

Three different cities in order can be chosen in $$5 \times 4 \times 3 = 60$$ ways. So the number of tidy plans is:

$$
60 \times 480^3 = 6{,}635{,}520{,}000
$$

"Tidy" means that version 1 is already fulfilled. Without that rule there are far more. Keep the three dates. For each day take any of 5 cities, 20 hotels, 30 restaurants for lunch, 30 for dinner, and 20 sights. Repeats and wrong cities are allowed. That gives:

$$
(5 \times 20 \times 30 \times 30 \times 20)^3 \approx 5.8 \times 10^{18}
$$

{{FIG:levels|The day-2 rules alone remove about half of the tidy plans. The limit for the whole trip leaves 178,128 of 6.6 billion, far too few to see as a bar.}}

A bar cannot show one in 37,251. A block of points can:

{{SCENE:ds_v32_plans|Each point is one tidy plan, and the block holds 37,251 of them. Version 2 puts out a little more than half of the lights. Version 3 leaves one. Turn the block to find it. The block stands for an average sample of the 6.6 billion plans, and the places of the points mean nothing.}}

This was a surprise for us. In our little country, the day-2 rules are easy to meet by luck: 46% of tidy plans fulfil them. The limit for the whole trip is tight for our prices, and it ties all three days together. Then only one tidy plan in 37,251 is right.

That is the lesson of step 3. You cannot see from the text how rare a right answer is. You must measure. And a rare answer is still not the same as a hard task, as the next part shows.

### To search and to check

{{FIG:rk9_lock|With blind guesses, a right plan takes many tries. Checking a whole right plan takes 12 look-ups.}}

| Question | Our measurement |
|---|---|
| How rare is a right plan among tidy plans? | 1 in 37,251 |
| How many tool calls did our careful solution use? | 86 |
| How many look-ups does the check of a right plan need? | $$3 \times 4 = 12$$, for 3 days with 4 places each |

Our solution asked once for the cities, 15 times for lists of places, and 70 times for the facts of one place. Then it put together all 480 days of each city and sorted them by price. Last, it joined the cheapest days that obey the rules. The first whole trip that it tried cost 1,746 CNY and was right.

So a good method makes a rare answer easy to find, for a **program**. A language model must plan its own search. It need not ask for all 70 places, and it can stop at the first right plan. With only three of the five cities, our program finds the same trip with 52 calls. But the model must choose what to ask, use the earlier results, and keep all the rules in view.

<details><summary>Is 1 in 37,251 true in practice? We guessed until it worked</summary>

If a guess is right with chance $$q$$, the average wait is $$1/q$$ guesses, here 37,251. We played 40 rounds of blind guessing, and it took 28,205 tidy guesses on average. Is that too far off? For 40 rounds, the average typically moves by about $$37{,}251 / \sqrt{40} = 5{,}890$$. We are 1.5 such steps away, so it is normal luck.

One check of our right plan took 19 millionths of a second on this Mac, on average over 20,000 checks. Some wrong plans are thrown out after fewer look-ups.

</details>

### Can the examiner be fooled?

An examiner who can be fooled is dangerous. The model may find the hole, because the hole gives points. So we gave our checker five wrong plans. One had the same place for lunch and dinner. Others had a hotel in another city, a hotel that does not exist, only two days, or too high a price. It caught all five.

It also refuses an answer with a broken form, such as a list where a name should be.

And one cheating solution tried to read the database itself. It got an error, because `db` is not in its box.

> [!WARNING] A common mistake
> Do not let the checker trust the answer. If the plan says "city: Suzhou", look up where the hotel really is. A checker that only compares the plan with itself will accept a hotel that does not exist.

> [!NOTE] What our miniature does not show
> We ran no language model on the task, so we do not know how hard it is for one. And our fence around the solution stops honest mistakes, not an attacker.

## Try it yourself

Make the trip limit tighter, from 1,900 to 1,700 CNY. First guess: how many of the 178,128 right plans are left, about half, or far fewer? Then count them. Start Python in the folder with our scripts, with NumPy installed. The third number of `counts` is the number of plans that obey all the rules:

```python
from v32_part9_trip import build_db, counts
print(counts(build_db(), 1700)[2])
```

<details><summary>What happens</summary>

Only 992 plans are left, less than 1%. Blind guessing now takes about 180 times longer. Our careful solution hardly notices: it needs the same 86 tool calls, and tries 6 whole trips, not 1. So "rare" and "hard" are two different things.

</details>

## Check yourself

<details><summary>Why may the builder's solution use only the tools?</summary>

The student has only the tools. If a solution works with them, the task can be solved. If it needs the database, perhaps it cannot.

</details>

<details><summary>Lunch costs 200, dinner 100, both are rated 4.5, the ticket is 120, and the hotel costs 800. Is day 2 right?</summary>

No. The hotel is in the highest row, and there the ticket must be **under** 120.

</details>

<details><summary>Only 1 tidy plan in 37,251 is right. Does this prove that the task is hard for a model?</summary>

No. It shows that blind guessing is slow. Our program found a right plan with 86 tool calls. To know how hard it is for a model, you must let a model try.

</details>

<details><summary>How many ordered choices of 3 different cities out of 5 are there?</summary>

5 × 4 × 3 = 60.

</details>

> [!TAKEAWAYS]
> - For general skills, an agent built 1,827 small worlds with 4,417 tasks.
> - It writes the data, the tools, and then the task with a solution and a checker.
> - The solution may use only the tools. If it passes a **correct** checker, the task can be solved from outside.
> - In our miniature, one tidy plan in 37,251 is right, and the check of a right plan takes 12 look-ups.
> - The day-2 rules alone let 46% of our tidy plans through. A rare answer and a hard task are not the same.
> - A good checker looks up every fact itself.

## The page on one map

{{MAP:v32-trip-planning-task}}

We know that our task can be solved, because we solved it. The paper gives no result for its own trip example. But it tested models on 50 tasks of this kind, and it asked if such practice helps on other tests. The next page has the numbers.

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

<!--PAGE
slug: v32-do-the-tasks-work
title: "Do the Invented Tasks Work? Pass@k, Table 5 and Figure 5"
description: "How the pass@100 filter decides which tasks stay, what four tries tell about a set of tasks, and whether practice in invented worlds helps elsewhere."
covers: "§3.2.3 (pass@100), §4.3, Table 5, Figure 5"
-->

A teacher writes a new exam and asks: is it any good? She gives it to a hundred students. If nobody passes, the exam may be broken. If everybody passes, the pass marks alone cannot say whose answer was better. And if students pass it but still fail in real life, it was the wrong exam.

The paper asks such questions about its [invented tasks](v32-trip-planning-task.md).

## One pass in a hundred tries {§3.2.3}

> [!PAPER] · §3.2.3 · page 11
> [![Only tasks with a non-zero pass@100 are kept](/img/papers/deepseek-v32/p9-pass100.png)](/img/papers/deepseek-v32/p9-pass100.png)
>
> **What it says:** They "retain only instances with non-zero pass@100, resulting in 1,827 environments and their corresponding tasks (4,417 in total)".
>
> **What it means:**
>
> Think of 100 tries at each task. If none passes, throw the task away. Perhaps the task is impossible, or perhaps the checker has a mistake. In both cases no try gets the reward for success, so that reward cannot say which try is better. It is like the group of failed tries in [the cold start](v32-cold-start.md#a-group-needs-one-good-try).
>
> The paper says that this step used DeepSeek-V3.2. It does not say how the tries were made, or if there were exactly 100 for each task. **From here on, we assume 100 independent tries.**

> [!DEFINITION] Pass@k
> The chance that **at least one** of $$k$$ tries passes. Pass@1 is the usual score. [The R1 series](/papers/deepseek-r1/r1-pass-at-k-voting-and-table-4) uses it for maths problems.

If one try passes with chance $$p$$, and the tries do not influence each other, all $$k$$ fail with chance $$(1-p)^k$$. So:

$$
\text{pass@}k = 1 - (1-p)^k
$$

Work it out for a hard task with $$p = 1\%$$ and $$k = 100$$: $$0.99^{100} = 0.366$$, so pass@100 is 63.4%.

What does this 63.4% count? Imagine that you repeat the **whole** experiment, 100 tries each time, again and again. In about 63 of 100 experiments at least one try passes, and the task stays. In the other 37 it is thrown away by bad luck.

{{FIG:keep|Tasks with no chance never stay. Tasks with a 3% chance almost always stay. In between, luck decides.}}

What this filter can do, and what it cannot:

- **It removes tasks that no try passes.** With $$p = 0$$, nothing passes. An impossible task goes too, if the checker is correct.
- **It also removes some good, very hard tasks.** At $$p = 0.1\%$$, only 9.5% of them stay.
- **It does not remove easy tasks.** A task that always passes stays too.
- **It does not see a fooled checker.** If a wrong plan passes by mistake, the task looks solvable. It stays, and practice may reward the trick.

### Two filters that pull in opposite directions

On [the first page of this part](part-9-practice-tasks-for-agents.md#why-must-all-the-tries-be-wrong), every failed try was good news. Here it is bad news:

| Task | It stays if | The filter removes |
|---|---|---|
| a search question about facts | the answer is right and **all** of a few tries fail | what is too easy |
| a general task | **at least one** try passes (100 tries in our example) | what looks impossible |

The best practice lies between the two. And remember: "no try passed" is not a proof that the task is impossible.

## Are the tasks hard enough? {§4.3}

> [!PAPER] · §4.3 · page 15
> [![The two questions of the experiment](/img/papers/deepseek-v32/p9-two-questions.png)](/img/papers/deepseek-v32/p9-two-questions.png)
>
> **What it says:** "First, are synthetic tasks sufficiently challenging for reinforcement learning? Second, how well do these synthetic tasks generalize, i.e., can they transfer to different downstream tasks or real-world environments?"
>
> **What it means:**
>
> "Synthetic" means invented. To "generalize" means that the skill also works elsewhere. For the first question, they took 50 general tasks at random and gave them to four models.

> [!PAPER] · Table 5 · page 16
> [![Table 5: pass@1, pass@2 and pass@4 of four models on the general tasks](/img/papers/deepseek-v32/p9-table5.png)](/img/papers/deepseek-v32/p9-table5.png)
>
> **What it says:** At one try, V3.2-Exp passes 12% and GPT-5-Thinking 62%. With four tries they pass 26% and 82%.
>
> **What it means:**
>
> The tasks are not too easy: even the best model fails about 38 of 100 single tries. They are not impossible either. The model that helped to build these worlds passes only 12%. So a model can help to build tasks that it rarely solves in a single try.
>
> Keep the size in mind. Say that 50 random tasks are tried once each. Then the usual 95% range around a score of 62% is about 13 points up or down. More tries for each task remove only a part of this luck. The choice of just 50 tasks stays.

## What more tries tell us

Here is a small puzzle in Table 5. GPT-5 passes 62% at one try. If you allow four tries, the formula says $$1 - 0.38^4 = 97.9\%$$. The paper measured 82%. Where are the missing 16 points?

Look at two small sets of tasks first. Which one gains more from a second try?

{{FIG:rk9_mix|Both sets have a score of 50% at one try. Only the coin flips gain from a second try.}}

Now with 50 tasks, and up to four tries:

{{SCENE:ds_v32_tasks|Two sets of 50 tasks. The height of a tower is the chance that at least one try passes. At one try, both sets have an average of 62%. At four tries the equal tasks reach 98%, but the mixed set stops at 82%: its easy tasks are full and its 15 hard ones stay low. The mix is our example, and it fits the scores of GPT-5 in Table 5.}}

The formula is right, but we used it wrongly. It is true for **one** task with one chance $$p$$. We put in the average of 50 different tasks. An average of 50% can hide ten coin flips, or five easy tasks and five hopeless ones.

Now the same comparison for Table 5:

{{FIG:table5|The dashed lines are the formula with one equal chance for all tasks. Both models gain much less from more tries.}}

| Model | 2 tries: formula | 2 tries: paper | 4 tries: formula | 4 tries: paper |
|---|---|---|---|---|
| V3.2-Exp | 22.6% | 18% | 40.0% | 26% |
| Sonnet 4.5 | 56.4% | 47% | 81.0% | 62% |
| Gemini 3.0 Pro | 76.0% | 65% | 94.2% | 74% |
| GPT-5-Thinking | 85.6% | 75% | 97.9% | 82% |

All eight values of the paper are lower. So the tasks are probably far from equal: some are much easier than others. The table cannot tell us how the chances are spread. For example, 15 tasks with a chance of 12% and 35 tasks with 83% would also give 62%, 75% and 82%. Tries on one task that are not independent, and the luck of 50 tasks, can add to the gap.

For practice, the tasks between "always" and "never" are good news. Where tries sometimes pass and sometimes fail, a model has something to compare.

<details><summary>For readers who like mathematics: the gap at two tries is a variance</summary>

Each task has its own $$p$$. Write $$\bar p$$ for the average over the tasks:

$$
\text{pass@}2 = 1 - \text{mean}\big((1-p)^2\big) = 1 - (1-\bar p)^2 - \mathrm{Var}(p)
$$

The second step uses one known fact: the mean of a square is the square of the mean plus the **variance**. The variance is the average squared distance from the mean. It measures how different the tasks are.

Check it with the picture. In the right-hand set, each $$p$$ is 0.5 away from the mean, so the variance is 0.25. Then $$1 - 0.25 - 0.25 = 50\%$$. In the left-hand set the variance is 0, and we get 75%.

Now turn it around for GPT-5. The formula gives 85.6%, the table says 75%. So we estimate a variance of about 0.106. This holds only if tries at one task do not influence each other, and the rounded scores of 50 tasks make it rough.

</details>

<details><summary>How many tasks were never solved? A guess from Table 5</summary>

Gemini's 51% of 50 tasks would be 25.5 tasks, and there are no half tasks. So one yes or no for each task cannot give this number. Probably the authors took the average of several tries. All four pass@4 values **are** whole numbers of tasks: 13, 31, 37 and 41. This fits exactly four tries for each task. That is **our guess**, not a statement of the paper.

Say that a task was solved in $$c$$ of 4 tries. Then pass@2 asks: if I pick 2 of the 4 tries, how often is at least one a success? There are 6 pairs, and $$\binom{4-c}{2}$$ of them hold only failures:

$$
\text{pass@}2 \text{ of this task} = 1 - \frac{\binom{4-c}{2}}{6}
$$

With 2 successes in 4 tries this is $$1 - 1/6 = 83.3\%$$. A computer can now test every mix of 50 tasks. It keeps those within half a point of all three rows:

| Model | Never solved | Solved 1 to 3 times | Solved 4 of 4 |
|---|---|---|---|
| V3.2-Exp | 37 | 10 to 13 | 0 to 3 |
| Sonnet 4.5 | 19 | 22 to 27 | 4 to 9 |
| Gemini 3.0 Pro | 13 | 21 to 29 | 8 to 16 |
| GPT-5-Thinking | 9 | 19 to 27 | 14 to 22 |

If our guess is right, GPT-5 never solved 9 of the 50 tasks. With equal tasks it would be about 1. With another number of tries, these counts change.

[![Terminal: the pass@100 filter, Table 5 against the formula, and the task mixes that fit](/img/papers/deepseek-v32/v32_part9_passk-run.png)](/img/papers/deepseek-v32/v32_part9_passk-run.png)

</details>

> [!WARNING] A common mistake
> Never compute pass@4 from an average pass@1. With independent tries, the true average pass@1 gives an upper limit for the true pass@4: the value for equally hard tasks. A mixed set of tasks lies below it. A score measured from a few tries can still land above it.

## Does the practice help elsewhere? {§4.3}

> [!PAPER] · §4.3 · page 15
> [![The experiment: RL only on synthetic tasks, without thinking](/img/papers/deepseek-v32/p9-only-synthetic.png)](/img/papers/deepseek-v32/p9-only-synthetic.png)
>
> **What it says:** To keep other effects out, "we conduct RL only on synthetic agentic tasks in non-thinking mode". They compare with V3.2-SFT, the start, and with V3.2-Exp, "trained with RL only in search and code environments".
>
> **What it means:**
>
> RL, reinforcement learning, is practice with a score. SFT, supervised fine-tuning, is learning from worked examples. V3.2-SFT is the model after that step. From there, it practises only in invented worlds, and then it takes other exams. They turn thinking off, so that longer thinking cannot explain a gain.
>
> "Only in search and code" is about the **agent** practice of V3.2-Exp. Section 3 says that this model also practised reasoning and human alignment.

The exams are three public tests. [τ²-bench](https://arxiv.org/abs/2506.07982) plays customer service for an airline, a shop and a phone company. MCP-Mark and MCP-Universe give the model tools from real programs: files, a PostgreSQL database, finance data, maps, 3D design.

> [!PAPER] · Figure 5 · page 16
> [![Figure 5: nine charts of scores during RL on synthetic data, with two flat reference lines](/img/papers/deepseek-v32/p9-figure5.png)](/img/papers/deepseek-v32/p9-figure5.png)
>
> **What it says:** "RL training of DeepSeek-V3.2-SFT using exclusively synthetic general agent data."
>
> **What it means:**
>
> Start with one chart, the overall score on τ²-bench. Higher is better. Table 2 defines this score as the average of the three success rates for airline, shop and phone company. So 0.8 means 80% on average over the three.
>
> 1. The green dashes are the start, SFT. They lie near 0.55.
> 2. The blue line is the model during practice. After about 1,900 steps it ends near 0.83.
> 3. The black dashes are V3.2-Exp, for comparison.
>
> Now look at the other eight. In all nine charts the blue line ends above both dashed lines.

We read some values from the charts by eye, so take them as rough:

| Exam | SFT (start) | V3.2-Exp | After practice |
|---|---|---|---|
| τ²-bench, overall | 0.55 | 0.46 | 0.83 |
| τ²-bench, telecom | 0.39 | 0.36 | 0.98 |
| MCP-Mark, files | 0.14 | 0.14 | 0.35 |
| MCP-Mark, PostgreSQL | 0.43 | 0.43 | 0.55 |
| MCP-Universe, finance | 0.47 | 0.46 | 0.63 |
| MCP-Universe, 3D design | 0.13 | 0.15 | 0.38 |

One thing does not add up. The three τ²-bench lines of V3.2-Exp average about 0.52 (0.505, 0.70 and 0.36), but its overall line is near 0.46. The paper does not explain the difference.

> [!PAPER] · §4.3 · page 16
> [![RL only on code and search does not help on these tests](/img/papers/deepseek-v32/p9-no-transfer.png)](/img/papers/deepseek-v32/p9-no-transfer.png)
>
> **What it says:** In contrast, "restricting RL to code and search scenarios does not improve performance on these benchmarks".
>
> **What it means:**
>
> In this experiment, practice on invented tasks raised the scores on other tests. V3.2-Exp, with agent practice on search and code, showed no steady gain over the start. It is a little higher in three charts (airline, location, 3D design), and equal or lower in the rest.
>
> Why? Perhaps the invented tasks taught it to combine strange tools and to follow several rules at once. That is a guess. The experiment does not test the reason.

It is a strong result for the smallest pile of Table 1. But read it with four doubts in mind:

1. **The black line is not a perfect control.** V3.2-Exp is another model. It differs in more than its agent tasks.
2. **The first blue point is already high.** On τ²-bench it stands near 0.67, while the start is at 0.55. The paper does not explain this early jump.
3. **The lines are noisy.** On 3D design, the score falls and rises by 0.1 between points. The charts show no error bars.
4. **The authors ran the tests themselves.** For the two MCP tests, they used their own version of the environment (§4.1).

## Try it yourself

Take four tasks with chances 1, 0.5, 0.5 and 0. Work out pass@1 and pass@2 by hand. Then put the average into the formula and compare.

<details><summary>The answer</summary>

Pass@1 is 50%. For two tries, the tasks give 1, 0.75, 0.75 and 0, so pass@2 is 62.5%. The formula with the average gives 75%. The variance is (0.25 + 0 + 0 + 0.25) / 4 = 0.125, which is exactly the gap.

</details>

## Check yourself

<details><summary>Each try at a task passes with a chance of 0.1%. How often does at least one of the next 100 tries pass?</summary>

In 1 - 0.999^100 = 9.5% of cases. So the filter usually throws this task away.

</details>

<details><summary>Name two kinds of bad tasks that this filter does not catch.</summary>

Tasks that are too easy, and tasks whose checker accepts a wrong answer.

</details>

<details><summary>Why is the paper's pass@4 lower than the formula with the average?</summary>

The likely main reason: the tasks are not equally hard. For a very hard task, a few more tries help little. Luck, and tries that are not independent, may add to the gap.

</details>

<details><summary>A failed try is good news for a search question and bad news for a general task. Why?</summary>

The search filter looks for questions that are not too easy, and its answer is checked separately. The general filter needs a sign that the task can be solved at all.

</details>

<details><summary>What does Figure 5 compare with the blue line?</summary>

The model before practice (SFT), and V3.2-Exp, whose agent practice was only on search and code.

</details>

> [!TAKEAWAYS]
> - A general task stays only if its measured pass@100 is not zero: at least one try passed.
> - The chance is $$1-(1-p)^k$$: with 100 independent tries and a 1% chance for each, a task stays in 63.4% of cases.
> - The filter removes tasks that no try passes. It does not see easy tasks or a fooled checker.
> - On 50 sampled tasks, V3.2-Exp passes 12% and GPT-5-Thinking 62% for a single try.
> - Four tries help less than the formula says. Tasks of different difficulty can explain this.
> - Practice only in invented worlds raised the scores on three outside tests. V3.2-Exp, with agent practice only on search and code, showed no steady gain.

## The page on one map

{{MAP:v32-do-the-tasks-work}}

The training is complete: a fast reader, stable practice, and many worlds to practise in. [Part 10](part-10-results.md) opens the exam results.

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [Chen et al. (2021), how to estimate pass@k for code](https://arxiv.org/abs/2107.03374) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
