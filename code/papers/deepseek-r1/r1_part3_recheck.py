"""Part 3: read the 64 saved answers of r1_part3_run.py again. No model is loaded.
The run cut out the final answer first and gave the same text to both checkers. Here each method reads the whole output.
Output: results/r1_part3_recheck_stdout.txt"""
import json, os
from common import Log, RESULTS
from r1_part3_rewards import accuracy_reward_ours, accuracy_reward_lib

log = Log('r1_part3_recheck')
RUNS = json.load(open(os.path.join(RESULTS, 'part3_run.json')))['runs']
every = [s for qs in RUNS.values() for q in qs for s in q['samples']]
log(f'the function final_answer found nothing in {sum(s["answer"] is None for s in every)}, an empty text in {sum(s["answer"] == "" for s in every)} of {len(every)} answers')
agree = 0
for mid, qs in RUNS.items():
    ours = lib = 0
    for q in qs:
        for k, s in enumerate(q['samples']):
            a, b = accuracy_reward_ours(s['text'], q['gold']), accuracy_reward_lib(s['text'], q['gold'])
            ours += a; lib += b; agree += a == b
            if a != b:
                log(f'{q["q"]}, sample {k}: ours {a:.0f}, math-verify {b:.0f}, ends with {s["text"][-60:]!r}')
    log(f'{mid}: right by our method {ours:.0f}/32, by math-verify {lib:.0f}/32')
    log(f'   tokens of each group of 8: {[sum(s["tokens"] for s in q["samples"]) for q in qs]}')
log(f'the two methods agree on {agree} of {len(every)} whole outputs')
