"""Page 2: in-context learning, measured. GPT-2 (2019) must name the capital of a country. We change only the prompt: 0, 1, 2, 4 or 8 solved
examples stand before the question. No weight changes. An answer counts if the first word of the continuation is right."""
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from h3_common import Log, heavy, save

P = dict(France='Paris', Germany='Berlin', Italy='Rome', Spain='Madrid', Japan='Tokyo', China='Beijing', Russia='Moscow', Egypt='Cairo', Greece='Athens',
         Austria='Vienna', Ireland='Dublin', Norway='Oslo', Sweden='Stockholm', Poland='Warsaw', Portugal='Lisbon', Hungary='Budapest', Cuba='Havana',
         Iraq='Baghdad', Iran='Tehran', Syria='Damascus', Lebanon='Beirut', Thailand='Bangkok', Kenya='Nairobi', Peru='Lima', Chile='Santiago',
         Canada='Ottawa', Turkey='Ankara', Finland='Helsinki', Denmark='Copenhagen', Belgium='Brussels')

if __name__ == '__main__':
    log = Log('h3_shots'); rows = []
    with heavy('h3_shots'), torch.no_grad():
        for name in ('gpt2', 'Qwen/Qwen2.5-0.5B'):
            tok, m = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
            log(f'-- {name}, {sum(p.numel() for p in m.parameters()) / 1e6:.0f} million parameters, base model'); rnd = random.Random(0)
            for k in (0, 1, 2, 4, 8):
                ok = n = 0
                for c, cap in P.items():
                    for _ in range(4 if k else 1):
                        ex = rnd.sample([x for x in P if x != c], k)
                        ids = tok(''.join(f'{x}: {P[x]}\n' for x in ex) + f'{c}:', return_tensors='pt').input_ids
                        for _ in range(5): ids = torch.cat([ids, m(ids).logits[:, -1:].argmax(-1)], 1)
                        words = tok.decode(ids[0]).split(f'{c}:')[-1].split()
                        ok += bool(words) and words[0].strip('.,').startswith(cap); n += 1
                rows.append([name, k, ok, n]); log(f'{k} examples in the prompt: {ok:3d} of {n:3d} right ({ok / n:.0%})')
    save('h3_shots', rows)
