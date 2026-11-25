"""Saved results of the series, cut down for the demo (tabs 2, 4 and 5). No model runs.

run.json   (tab 4) the two Part 8 training logs (results/r1_part8_log_{instruct,base}.jsonl), every logged field of
           every step; the saved groups of answers (r1_part8_samples_*.json); the held-out evaluation before and after
           (r1_part8_eval_*.json: the summaries and the first four questions, as Part 8 prints them).
think.json (tab 5) Part 4's 320 saved answers (r1_part4_gen_{base,distill}.jsonl, 20 MATH-500 problems x 8 samples):
           for every answer its length, whether it hit the limit, its final answer and whether it is right (graded
           with the same functions as ../r1_part4_analyze.py), and its counts of reflection words; the full text of
           samples 0 to 2 of every problem; and the summary numbers of results/r1_part4.json.
rewards.json (tab 2) real answers for the reward rules: picked from the Part 8 samples, with the rewards the run logged.
Run: ~/.venvs/attn/bin/python code/papers/deepseek-r1/demo/export_run.py   (needs math_verify; a few seconds)"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SERIES, '..', '..', '..'))
RES = os.path.join(SERIES, 'results')
OUT = os.path.join(ROOT, 'public', 'demos', 'deepseek-r1')
sys.path.insert(0, SERIES)
import r1_part4_analyze as p4                                                      # noqa: E402
from minir1.rewards import accuracy_reward, format_reward                          # noqa: E402


def load_jsonl(name):
    return [json.loads(l) for l in open(os.path.join(RES, name))]


def dump(name, data):
    path = os.path.join(OUT, name)
    json.dump(data, open(path, 'w'), separators=(',', ':'), ensure_ascii=False)
    print(f'wrote {os.path.relpath(path, ROOT)}: {os.path.getsize(path) / 1e3:.0f} kB')


# ---------------- run.json ----------------
KEYS = ['step', 'reward', 'acc', 'fmt', 'length', 'kl', 'clipped', 'zero_std_groups', 'seconds']
run = {}
for name in ['instruct', 'base']:
    log = load_jsonl(f'r1_part8_log_{name}.jsonl')
    ev = json.load(open(os.path.join(RES, f'r1_part8_eval_{name}.json')))
    samples = json.load(open(os.path.join(RES, f'r1_part8_samples_{name}.json')))
    for s in samples:                                                  # the rules give the logged rewards again
        for a in s['answers']:
            assert accuracy_reward(a['text'], s['gold']) == a['acc'] and format_reward(a['text']) == a['fmt']
    run[name] = dict(cfg=ev['cfg'], log=[[round(r[k], 6) if isinstance(r[k], float) else r[k] for k in KEYS] for r in log],
                     keys=KEYS, before=ev['before'], after=ev['after'], samples=samples,
                     heldout=[dict(question=b['question'], gold=b['gold'],
                                   before=dict(text=b['text'], acc=b['acc'], fmt=b['fmt'], length=b['length']),
                                   after=dict(text=a['text'], acc=a['acc'], fmt=a['fmt'], length=a['length']))
                              for b, a in list(zip(ev['out_before'], ev['out_after']))[:4]])
    print(f'{name}: {len(log)} steps, {len(samples)} saved groups, held-out accuracy {ev["before"]["acc"]} -> {ev["after"]["acc"]}')
dump('run.json', run)

# ---------------- think.json ----------------
problems = json.load(open(os.path.join(RES, 'r1_part4_problems.json')))
P = {p['idx']: p for p in problems}
summary = json.load(open(os.path.join(RES, 'r1_part4.json')))
answers, texts = [], {}
for tag in ['base', 'distill']:
    rows = load_jsonl(f'r1_part4_gen_{tag}.jsonl')
    n_ok = 0
    for r in rows:
        gold = P[r['idx']]['answer']
        pred = None if r['truncated'] else p4.extract(p4.final_part(r['text'], tag))
        ok = p4.correct_m2(pred, gold)
        n_ok += ok
        refl = p4.reflect_m1(r['text'])
        answers.append(dict(model=tag, idx=r['idx'], sample=r['sample'], tokens=r['n_tokens'], truncated=r['truncated'],
                            pred=pred, correct=bool(ok), wait=refl['wait'], check=refl['let me check'],
                            alt=refl['alternatively']))
        if r['sample'] <= 2:                          # the site prints no U+2014, so a dash the model wrote becomes ' - '
            texts[f"{tag}-{r['idx']}-{r['sample']}"] = r['text'].replace(chr(0x2014), ' - ')
    # the same totals as results/r1_part4_stdout.txt
    assert n_ok == {'base': 101, 'distill': 61}[tag], (tag, n_ok)
    print(f'{tag}: {len(rows)} answers, {n_ok} right (as r1_part4_stdout.txt)')
keep = ['pass1', 'cons', 'passk', 'k', 'n', 'truncated', 'len_mean', 'len_correct', 'len_wrong', 'hist_edges',
        'hist_correct', 'hist_wrong', 'reflect_total', 'reflect_per_answer', 'has_wait', 'per_problem',
        'grpo_pos_len', 'grpo_neg_len']
dump('think.json', dict(problems=problems, summary={t: {k: summary[t][k] for k in keep} for t in summary},
                        answers=answers, texts=texts,
                        settings='20 MATH-500 problems (seed 0) x 8 samples, temperature 0.6, top-p 0.95, '
                                 'at most 2,048 new tokens, on an Apple laptop (mps)'))

# ---------------- rewards.json ----------------
ins = {s['step']: s for s in run['instruct']['samples']}
base = {s['step']: s for s in run['base']['samples']}
pick = [  # (label, group, answer index)
    ('Right and well formed', ins[100], 0),
    ('Right number, broken format', ins[3], 4),
    ('No closing think tag', ins[1], 1),
    ('A space inside a number', ins[25], 5),
    ('A sum left unworked', ins[1], 3),
    ('The template copied', base[2], None),
]
presets = []
for label, g, i in pick:
    if i is None:                                        # the base answer that copies "reasoning process here"
        i = next(k for k, a in enumerate(g['answers']) if 'reasoning process here' in a['text'])
    a = g['answers'][i]
    presets.append(dict(label=label, question=g['question'], gold=g['gold'], text=a['text'], acc=a['acc'], fmt=a['fmt'],
                        source=f"Part 8, {'Instruct' if g in run['instruct']['samples'] else 'base'} run, "
                               f"training step {g['step']}, answer {i + 1} of 8"))
dump('rewards.json', presets)
