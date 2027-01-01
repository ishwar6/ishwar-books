"""Page 4: the same small model answers the same 60 multiplications in three ways.
  1. at once: only the number;  2. with steps: it may write its work first;  3. with a tool: it writes CALC(...), our loop runs it and gives the result back.
Model: Qwen2.5-1.5B-Instruct (2024), greedy. The model decides what to write; the calculator is ordinary Python."""
import random, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from h3_common import Log, heavy, save

NAME, N = 'Qwen/Qwen2.5-1.5B-Instruct', 60
rnd = random.Random(7)
TASKS = [(rnd.randint(12, 99), rnd.randint(112, 999)) for _ in range(N)]
ONCE = 'What is {a} times {b}? Reply with the number only.'
STEPS = 'What is {a} times {b}? Work it out step by step: split {a} into tens and ones, multiply each part, then add. End with "Answer: " and the number.'
TOOL = ('You cannot do arithmetic yourself. You have one tool. To use it, write exactly CALC(expression), for example CALC(3*4), and stop. '
        'You will get the result. Then give the final answer as "Answer: " and the number.')


def last(t):
    t = t.split('Answer:')[-1] if 'Answer:' in t else t
    n = re.findall(r'\d+', t.replace(',', '')); return int(n[-1]) if n else None


if __name__ == '__main__':
    log = Log('h3_tools'); dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    with heavy('h3_tools'), torch.no_grad():
        tok = AutoTokenizer.from_pretrained(NAME, padding_side='left'); m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16).to(dev).eval()

        def ask(chats, n):
            out = []
            for i in range(0, len(chats), 20):
                x = tok([tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in chats[i:i + 20]], return_tensors='pt', padding=True).to(dev)
                y = m.generate(**x, max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
                out += tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
            return out
        res, count = {}, lambda ts: sum(len(tok(t).input_ids) for t in ts) / len(ts)
        for key, q, n in (('at once', ONCE, 12), ('with steps', STEPS, 800)):
            a = ask([[{'role': 'user', 'content': q.format(a=x, b=y)}] for x, y in TASKS], n)
            res[key] = [a, [last(t) == x * y for t, (x, y) in zip(a, TASKS)], count(a)]
        chats = [[{'role': 'system', 'content': TOOL}, {'role': 'user', 'content': f'What is {x} times {y}?'}] for x, y in TASKS]
        first = ask(chats, 40); calls = 0
        for c, t in zip(chats, first):
            k = re.search(r'CALC\(([\d\s*x+()-]+)\)', t)
            if k:
                calls += 1; c += [{'role': 'assistant', 'content': k[0]}, {'role': 'user', 'content': f'Result: {eval(k[1].replace("x", "*"), {"__builtins__": {}})}'}]
            else: c += [{'role': 'assistant', 'content': t}, {'role': 'user', 'content': 'No tool call found.'}]
        end = ask(chats, 40); res['with a tool'] = [end, [last(t) == x * y for t, (x, y) in zip(end, TASKS)], count(first) + count(end)]
    x, y = TASKS[0]
    log(f'-- one task: {x} times {y} = {x * y}')
    log('>>> at once'); log(res['at once'][0][0].strip()); log('>>> with steps'); [log(l) for l in res['with steps'][0][0].split('\n') if l.strip()]
    log('>>> with a tool'); [log(f'{c["role"]:>10s}: {c["content"]}') for c in chats[0][1:]]; log(f'{"assistant":>10s}: {end[0].strip()}')
    log(); log(f'-- all {N} tasks (a number from 12 to 99 times a number from 112 to 999)')
    for k, (a, ok, n) in res.items(): log(f'{k:12s} {sum(ok):3d} of {N} right ({sum(ok) / N:4.0%}), {n:5.0f} tokens written on average')
    log(f'tool calls that our loop could read: {calls} of {N}')
    save('h3_tools', {k: {'right': sum(v[1]), 'n': N, 'tokens': v[2], 'text': v[0]} for k, v in res.items()} | {'calls': calls, 'tasks': TASKS})
