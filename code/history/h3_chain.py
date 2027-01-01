"""Page 5: small mistakes add up. A chain is one long task of 20 steps. At each step the model takes the last result and subtracts a number.
Its own answer goes into the next step, so one mistake spoils the rest. Then the same chains run with a check after each step: a program
tests the step, and after a wrong answer the model gets up to three more tries, with some chance in its choice of words.
Model: Qwen2.5-1.5B-Instruct. 200 chains. Real tasks can recover from some mistakes, and their steps are not equally hard: this is a clean case."""
import random, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from h3_common import Log, heavy, save

NAME, CH, K = 'Qwen/Qwen2.5-1.5B-Instruct', 200, 20

if __name__ == '__main__':
    log = Log('h3_chain'); dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; rnd = random.Random(3); torch.manual_seed(0)
    start = [rnd.randint(950, 999) for _ in range(CH)]; take = [[rnd.randint(12, 39) for _ in range(K)] for _ in range(CH)]
    with heavy('h3_chain'), torch.no_grad():
        tok = AutoTokenizer.from_pretrained(NAME, padding_side='left'); m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16).to(dev).eval()

        def ask(pairs, sample=False):
            if not pairs: return []
            x = tok([tok.apply_chat_template([{'role': 'user', 'content': f'What is {a} - {b}? Reply with the number only.'}], add_generation_prompt=True, tokenize=False) for a, b in pairs],
                    return_tensors='pt', padding=True).to(dev)
            kw = dict(do_sample=True, temperature=1.0, top_p=.95, top_k=50) if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
            y = m.generate(**x, max_new_tokens=8, pad_token_id=tok.pad_token_id, **kw)
            f = [re.findall(r'-?\d+', t.replace(',', '')) for t in tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)]
            return [int(t[0]) if t else 0 for t in f]
        out = {}
        for check in (False, True):
            now, ok, good, steps, extra = list(start), [True] * CH, [], 0, 0
            for k in range(K):
                pairs = [(now[i], take[i][k]) for i in range(CH)]; new = ask(pairs); right = [n == a - b for n, (a, b) in zip(new, pairs)]
                if not check: steps += sum(right)
                if check:
                    for _ in range(3):
                        bad = [i for i in range(CH) if not right[i]]; extra += len(bad)
                        for i, n in zip(bad, ask([pairs[i] for i in bad], True)):
                            if n == pairs[i][0] - pairs[i][1]: new[i], right[i] = n, True
                ok = [o and r for o, r in zip(ok, right)]; now = new; good.append(sum(ok))
            out[check] = good
            if not check: p = steps / (CH * K)
    log(f'one step alone is right in {p:.1%} of {CH * K:,} cases'); log()
    log(f'{"steps":>6s} {"chains still right":>20s} {"p to the power k":>18s} {"with a check":>14s}')
    for k in (1, 2, 5, 10, 15, 20): log(f'{k:6d} {out[False][k - 1]:12d} ({out[False][k - 1] / CH:4.0%}) {p ** k:17.0%} {out[True][k - 1]:8d} ({out[True][k - 1] / CH:4.0%})')
    log(f'the check cost {extra} extra tries for {CH * K:,} steps')
    save('h3_chain', {'p': p, 'plain': out[False], 'checked': out[True], 'n': CH, 'extra': extra})
