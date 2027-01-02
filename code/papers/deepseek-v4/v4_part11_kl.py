"""Part 11: the whole list or one word? A student (Qwen2.5-0.5B-Instruct) writes answers, and a teacher (Qwen2.5-1.5B-Instruct) reads them. At each
position we compute the reverse KL over the full vocabulary, and estimates from single tokens: 2,000 new draws from the student for the KL, 20 of them
for the gradient of the scores. Nothing is trained. --report prints the saved result again without running the models."""
import json, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, save, heavy, RESULTS

S, T = 'Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-1.5B-Instruct'
ASK = ['A shop sells pens for 3 euros. How much are 14 pens?', 'Why is the sky blue?', 'Write a Python function that reverses a string.', 'Name three rivers in Europe and say where they end.',
       'What is 15% of 240?', 'Explain what a mixture of experts is.', 'Give me a short recipe for soup.', 'Who wrote Faust, and what is it about?']


def report(d):
    log = Log('v4_part11_kl'); log(f'student {S}, teacher {T}'); log(f'{d["n"]} places in the text, {d["vocab"]:,} possible tokens at each place')
    log(f'full list: the mean gap between student and teacher is {d["kl"]:.3f}'); log(f'one token, 2,000 draws at each place: the mean is {d["one"]:.3f}, so it is right on average')
    log(f'standard deviation of the single draws, mean over all places: {d["spread"]:.3f}'); log(f'draws below zero: {d["neg"]:.0%}')
    log(f'gradient of the scores, mean over all places: length {d["slope"]:.3f}, RMS error of one token {d["err"]:.3f} (20 separate tries)')


if __name__ == '__main__':
    if '--report' in sys.argv: report(json.load(open(os.path.join(RESULTS, 'v4_part11_kl.json')))); sys.exit()
    with heavy('v4 part11 kl'), torch.no_grad():
        dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; tok = AutoTokenizer.from_pretrained(S); torch.manual_seed(0)
        s, t = (AutoModelForCausalLM.from_pretrained(n, dtype=torch.float16).to(dev).eval() for n in (S, T)); P, Q = [], []
        for q in ASK:
            x = tok.apply_chat_template([{'role': 'user', 'content': q}], add_generation_prompt=True, return_tensors='pt', return_dict=True)['input_ids'].to(dev)
            y = s.generate(x, attention_mask=torch.ones_like(x), do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, max_new_tokens=100, pad_token_id=tok.eos_token_id)
            n = x.shape[1] - 1; V = len(tok)
            P.append(s(y).logits[0, n:-1, :V].float().cpu().double()); Q.append(t(y).logits[0, n:-1, :V].float().cpu().double())
    lp, lq = torch.cat(P).log_softmax(-1), torch.cat(Q).log_softmax(-1); p, gap = lp.exp(), lp - lq; kl = (p * gap).sum(-1)
    N = len(p)
    g = torch.Generator().manual_seed(1); y = torch.multinomial(p, 2000, replacement=True, generator=g); one = gap.gather(1, y)           # 2,000 draws for each place
    spread = one.std(1).mean()
    full = p * (gap - kl[:, None])                                                                                            # slope of the KL for each word score
    k = 20; err = torch.zeros(N, dtype=torch.double); mean = torch.zeros_like(full)
    for j in range(k):
        a = gap.gather(1, y[:, j:j + 1]); e = -p * a; e.scatter_add_(1, y[:, j:j + 1], a); err += ((e - full) ** 2).sum(1) / k; mean += e / k
    d = {'n': N, 'vocab': p.shape[1], 'kl': kl.mean().item(), 'one': one.mean().item(), 'spread': spread.item(), 'neg': (one < 0).double().mean().item(), 'slope': full.norm(dim=1).mean().item(), 'err': err.sqrt().mean().item()}; report(d); save('v4_part11_kl', d)
