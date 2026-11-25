"""What Python says, for check_browser.mjs to compare with the page (results/reference.json).

1. The reward rules (minir1/rewards.py) and the template (minir1/template.py) on hand-made cases and on every saved
   answer the demo shows: the Part 8 groups and held-out answers (public/demos/deepseek-r1/run.json) and the reward
   presets (rewards.json).
2. One GRPO loss (minir1/grpo.py: group_advantages, grpo_loss) on the log-probabilities saved in grpo.json, for many
   settings of the page: group, learning rate, group size G, epsilon, beta, flipped rewards.
3. pass@k and cons@k (../r1_part7_passk.py's functions) on its own cases.
Run: ~/.venvs/attn/bin/python code/papers/deepseek-r1/demo/make_reference.py   (CPU, a few seconds)"""
import itertools, json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SERIES, '..', '..', '..'))
PUB = os.path.join(ROOT, 'public', 'demos', 'deepseek-r1')
sys.path.insert(0, SERIES)
from minir1.template import make_prompt                                            # noqa: E402
from minir1.rewards import extract_answer, to_number, accuracy_reward, format_reward  # noqa: E402
from minir1.grpo import group_advantages, grpo_loss                                # noqa: E402

lines = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    lines.append(s)


def safe(f, *a):
    """The value, or the name of the error Python raises (the page must show an error at the same place)."""
    try:
        v = f(*a)
        return None if v is None else (str(v) if not isinstance(v, float) else v)
    except Exception as e:                                                            # noqa: BLE001
        return f'error: {type(e).__name__}'


# ---------------- 1. rewards ----------------
run = json.load(open(os.path.join(PUB, 'run.json')))
presets = json.load(open(os.path.join(PUB, 'rewards.json')))
HAND = [  # (completion or answer, gold); answers without tags are wrapped like ../r1_part8_check.py does
    ('18', '18'), ('$1,250.00', '1250'), ('3 + 4 = 7', '7'), ('1/2', '2'), ('1e3', '3'), ('\\boxed{36/2}', '18'),
    ('10 - 2', '8'), ('2^3', '8'), ('x = -3', '-3'), ('-7/4', '-1.75'), ('\\frac{1}{2}', '0.5'), ('\\dfrac{3}{4}', '0.75'),
    ('8, 000 flowers', '8000'), ('1,250,000', '1250000'), ('12.50 dollars', '12.5'), ('50%', '50'), ('1.5e-1', '0.15'),
    ('1e400', '1'), ('5/0', '5'), ('\\boxed{\\frac{1}{2}', '0.5'), ('none', '0'), ('-0', '0'), ('٣', '3'), ('3.0', '3'),
    ('18 \\text{ dollars}', '18'), ('\\$18', '18'), ('2 * 9', '18'), ('(-2)', '-2'), ('1_000', '1000'), ('7', '7/1'),
    ('7', 'x'), ('the answer is 42.', '42'), ('42.5.', '42.5'), ('v2 is 9', '9'), ('9 x', '9'),
]
cases = [dict(text=f'<think>x</think><answer>{a}</answer>', gold=g) for a, g in HAND]
cases += [dict(text=t, gold='5') for t in [
    '<think> 2 + 3 = 5 </think> <answer> 5 </answer>', '<think> </think><answer> </answer>',
    '<think> a </think><think> b </think><answer> 5 </answer>', '<think> a </think><answer> 5 </answer> more',
    '<think> a <answer> 5 </answer>', 'text <think> a </think><answer> 5 </answer>', '<think> a </think> b <answer> 5 </answer>',
    '<think>a</think>\n\n<answer>5</answer>\n', '<answer> 5 </answer>', '']]
for name in ['instruct', 'base']:
    for s in run[name]['samples']:
        cases += [dict(text=a['text'], gold=s['gold']) for a in s['answers']]
    for h in run[name]['heldout']:
        cases += [dict(text=h[w]['text'], gold=h['gold']) for w in ('before', 'after')]
cases += [dict(text=p['text'], gold=p['gold']) for p in presets]
for c in cases:
    ans = extract_answer(c['text'])
    c.update(answer=ans, value=None if ans is None else safe(to_number, ans),
             acc=safe(accuracy_reward, c['text'], c['gold']), fmt=format_reward(c['text']))
prompts = [dict(question=q, prompt=make_prompt(q)) for q in
           {p['question'] for p in presets} | {'  What is 2 + 3...  ', 'Is 7 prime?'}]
log(f'rewards: {len(cases)} cases, {sum(1 for c in cases if c["acc"] == 1.0)} with accuracy 1, '
    f'{sum(c["fmt"] for c in cases):.0f} with format 1, {sum(1 for c in cases if str(c["acc"]).startswith("error"))} raise an error')

# ---------------- 2. one GRPO loss on the saved log-probabilities ----------------
grpo = json.load(open(os.path.join(PUB, 'grpo.json')))
settings = []
for gi, g in enumerate(grpo['groups']):
    for lr, G, eps, beta in itertools.product(grpo['lrs'], [2, 4, 8], [0.2, 0.05], [0.04, 0.0, 0.3]):
        settings.append(dict(group=gi, lr=lr, G=G, eps=eps, beta=beta, flip=[]))
    settings.append(dict(group=gi, lr=grpo['lrs'][0], G=8, eps=0.1, beta=0.1, flip=[0, 3]))
for st in settings:
    g = grpo['groups'][st['group']]
    ans = g['answers'][:st['G']]
    acc = [1.0 - a['acc'] if i in st['flip'] else a['acc'] for i, a in enumerate(ans)]
    rewards = torch.tensor(acc) + torch.tensor([a['fmt'] for a in ans])
    adv = group_advantages(rewards, st['G'])
    T = max(len(a['old']) for a in ans)
    pad = lambda x: x + [0.0] * (T - len(x))                                            # noqa: E731
    old = torch.tensor([pad(a['old']) for a in ans])
    new = torch.tensor([pad(a['new'][st['lr']]) for a in ans])
    mask = torch.tensor([[1] * len(a['old']) + [0] * (T - len(a['old'])) for a in ans])
    loss, s = grpo_loss(new, old, old, adv, mask, st['eps'], st['beta'])                 # pi_ref = pi_old here
    st.update(adv=[round(x, 7) for x in adv.tolist()], loss=float(loss), kl=s['kl_sum'] / s['tokens'],
              clipped=s['clipped_sum'] / s['tokens'])
log(f'GRPO: {len(settings)} settings over {len(grpo["groups"])} groups; e.g. group step {grpo["groups"][-1]["step"]}, '
    f'lr {settings[-1]["lr"]}, G 8, eps 0.1, beta 0.1, answers 1 and 4 flipped: loss {settings[-1]["loss"]:+.6f}')

# ---------------- 3. pass@k and cons@k ----------------
import ast, math                                                                         # noqa: E402
tree = ast.parse(open(os.path.join(SERIES, 'r1_part7_passk.py')).read())
ns = dict(math=math)
for node in tree.body:                                   # only the function definitions, so nothing else runs or writes
    if isinstance(node, ast.FunctionDef) and node.name in ('pass_at_k_comb', 'cons_at_k_own'):
        exec(compile(ast.Module([node], []), 'r1_part7_passk.py', 'exec'), ns)
pass_at_k = ns['pass_at_k_comb']
passk = [dict(n=n, c=c, k=k, v=pass_at_k(n, c, k)) for n in (4, 8, 16, 64) for c in range(0, n + 1, max(1, n // 8))
         for k in (1, 2, 4, 8, 16) if k <= n]
cons_cases = [('plurality right', ['12', '7', '12', '9', '12', '7', '3', '12'], '12'),
              ('plurality wrong', ['7', '12', '7', '7', '12', '9', '7', '3'], '12'),
              ('right but only 3 of 8', ['12', '5', '12', '7', '9', '12', '4', '6'], '12'),
              ('tie 2-2', ['12', '7', '7', '12'], '12'), ('tie 2-2, wrong first', ['7', '12', '7', '12'], '12'),
              ('unfinished answers', [None, None, '12', '7', None, '12', None, None], '12')]
cons = [dict(name=n, answers=a, gold=g, fraction=ns['cons_at_k_own'](a, g), first=ns['cons_at_k_own'](a, g, 'first'))
        for n, a, g in cons_cases]
log(f'pass@k: {len(passk)} values (math.comb form); cons@k: {len(cons)} cases')

json.dump(dict(cases=cases, prompts=prompts, grpo=settings, passk=passk, cons=cons),
          open(os.path.join(HERE, 'results', 'reference.json'), 'w'), ensure_ascii=False)
open(os.path.join(HERE, 'results', 'reference_stdout.txt'), 'w').write('\n'.join(lines) + '\n')
log('wrote results/reference.json')
