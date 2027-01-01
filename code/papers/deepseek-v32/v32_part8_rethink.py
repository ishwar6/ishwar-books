"""Part 8: does a model think again when its first thoughts are taken away? A small real test with Qwen3-0.6B.
Each puzzle needs the prices of three things, and only a tool knows the prices. Turn 1: the model thinks and asks for one price.
We answer. Turn 2 then runs twice from the same state: with the thoughts of turn 1 still in the text, and without them.
We count the tokens of thinking in turn 2, and check whether the next call asks for a price that is still missing."""
import json, re, statistics as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, heavy, save, timer

log = Log('v32_part8_rethink')
MODEL, SAMPLES, MAX_NEW = 'Qwen/Qwen3-0.6B', 3, 900
SYSTEM = ('You help Mira with shopping. You do not know any price. Ask the tool for one price in each reply, and then stop, like this:\n'
          '<tool_call>\n{"name": "price", "arguments": {"item": "milk"}}\n</tool_call>\nWhen you know all the prices, give the total in one sentence.')
THINGS = [('teapot', 'cup', 'spoon'), ('candle', 'lamp', 'match'), ('apple', 'pear', 'plum'), ('pen', 'notebook', 'ruler'),
          ('rope', 'hook', 'nail'), ('bread', 'cheese', 'honey'), ('scarf', 'hat', 'glove'), ('tulip', 'rose', 'fern')]
COUNTS = [(2, 5, 3), (4, 1, 6), (3, 7, 2), (5, 2, 4), (1, 6, 8), (2, 3, 1), (2, 4, 5), (6, 3, 2)]
PRICE = [7, 3, 12, 9, 4, 15, 8, 6]
P = [(f'Mira buys {a} of item "{x}", {b} of item "{y}" and {c} of item "{z}". She has a coupon that takes 2 coins off the total. How much does she pay?', (x, y, z), PRICE[i])
     for i, ((x, y, z), (a, b, c)) in enumerate(zip(THINGS, COUNTS))]
CALL = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.S)


def item(text):
    """The item that the first call of a reply asks for, or None."""
    m = CALL.search(text)
    try:
        return json.loads(m[1])['arguments']['item'].strip().lower() if m else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(dev).eval()
    torch.manual_seed(0)
    size = lambda t: len(tok.encode(CALL.sub('', t.split('</think>')[0]).replace('<think>', '').strip()))      # thinking, without the call itself

    def write(prompts):
        b = tok(prompts, return_tensors='pt', padding=True).to(dev)
        with torch.no_grad():
            o = model.generate(**b, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id)
        return [re.split(r'<\|im_end\|>|<\|endoftext\|>', tok.decode(x[b['input_ids'].shape[1]:]))[0] for x in o]

    todo = [p for p in P for _ in range(SAMPLES)]
    base = [f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n' for q, _, _ in todo]
    first = write(base)
    after = lambda t: t.split('</think>')[1] if '</think>' in t else ''
    use = [i for i, t in enumerate(first) if item(after(t)) in todo[i][1]]
    prompts = {True: [], False: []}
    for i in use:
        thought, got = first[i].split('</think>')[0].strip(), item(after(first[i]))
        call = f'<tool_call>\n{{"name": "price", "arguments": {{"item": "{got}"}}}}\n</tool_call>'      # one call in each turn
        result = f'<|im_end|>\n<|im_start|>user\n<tool_response>\n{got}: {todo[i][2]} coins each\n</tool_response><|im_end|>\n<|im_start|>assistant\n'
        prompts[True].append(base[i] + thought + '\n</think>\n\n' + call + result)
        prompts[False].append(base[i] + call + result)
    res = {}
    for keep in (True, False):
        out = write(prompts[keep])
        ok = [item(t) in [x for x in todo[i][1] if x != item(after(first[i]))] for t, i in zip(out, use)]   # a call anywhere in the reply
        res[keep] = dict(tokens=[size(t) for t in out], ok=ok, early=sum('</think>' not in t and bool(CALL.search(t)) for t in out), none=sum(CALL.search(t) is None for t in out), texts=out)
    return first, use, res, [size(first[i]) for i in use]


if __name__ == '__main__':
    with heavy('part8'):
        t = timer(); first, use, res, n1 = main()
    k, d = res[True], res[False]
    log(f'{MODEL}: {len(P)} puzzles x {SAMPLES} tries, {t():.0f} s on this Mac')
    log(f'turn 1 asked for a price that is needed in {len(use)} of {len(first)} tries; we go on with those')
    log(f'thinking in turn 1, median: {st.median(n1):.0f} tokens')
    log()
    log('                              thoughts kept   thoughts dropped')
    log(f'thinking in turn 2, median   {st.median(k["tokens"]):>14.0f}{st.median(d["tokens"]):>19.0f}')
    log(f'thinking in turn 2, mean     {st.mean(k["tokens"]):>14.0f}{st.mean(d["tokens"]):>19.0f}')
    log(f'next call is a missing price {sum(k["ok"]):>11}/{len(use)}{sum(d["ok"]):>16}/{len(use)}')
    log(f'  of these replies, no call at all{k["none"]:>10}{d["none"]:>19}')
    log(f'  call made inside the thinking   {k["early"]:>10}{d["early"]:>19}')
    more = sum(b > a for a, b in zip(k['tokens'], d['tokens']))
    log(f'more thinking without the old thoughts: {more} of {len(use)} pairs')
    save('v32_part8_rethink', dict(turn1=n1, kept=k, dropped=d, pairs=len(use), more=more, tries=len(first), first=[first[i] for i in use]))
