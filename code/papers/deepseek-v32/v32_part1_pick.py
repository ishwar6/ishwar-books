"""Part 1c: look inside. Which earlier words does a real model read when it writes the next one?"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, save

log = Log('v32_part1_pick')
torch.manual_seed(0)
name = 'Qwen/Qwen2.5-0.5B'
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation='eager').eval()

text = ('Mira hid the silver key inside the blue teapot. Then she fed the cat, watered the plants, '
        'washed two cups, read a letter from her brother and closed the curtains. '
        'In the morning she needed the silver key, so she looked inside the blue')
ids = tok(text, return_tensors='pt').input_ids
with torch.no_grad():
    o = model(ids, output_attentions=True)
p = o.logits[0, -1].softmax(-1)
words = [tok.decode(i) for i in ids[0]]
log('text:', text)
log(f'{len(words)} tokens. The model says the next word is{tok.decode(p.argmax())!r} with probability {p.max():.2f}')
# the last token's attention: every layer and head added up, without the first token (a resting place) and the last itself
a = torch.stack(o.attentions)[:, 0, :, -1].mean((0, 1))           # (L,)
log(f'the first token takes {a[0]:.0%} of the attention, the last token itself {a[-1]:.0%}')
rest = a[1:-1] / a[1:-1].sum()
log(f'the other {len(rest)} tokens share the rest. The most read:')
order = rest.argsort(descending=True)
for i in order[:8]:
    log(f'  place {int(i) + 2:>3}  {words[int(i) + 1]!r:<12} {rest[i]:>6.1%}  ' + '#' * round(rest[i].item() * 100))
log(f'the top 8 of {len(rest)} hold {rest[order[:8]].sum():.0%}; the bottom half holds {rest[order[len(rest) // 2:]].sum():.0%}')
save('v32_part1_pick', {'words': words, 'share': [0] + rest.tolist() + [0], 'first': a[0].item(), 'last': a[-1].item(),
                        'next': tok.decode(p.argmax()), 'p': p.max().item()})
