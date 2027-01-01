"""Cross-attention: a tiny example with its shapes, the scores of Luong et al. by hand, and the alignment that a small translation model learned.
Usage: python part1_cross.py   (writes results/part1_cross.json; Helsinki-NLP/opus-mt-en-de, CPU)"""
import json, math
import torch
from transformers import MarianMTModel, MarianTokenizer

OUT = {}
soft = lambda x: torch.softmax(x, -1)

# 1. two German words ask, three English words answer: Q is 2 x 2 here, K and V are 3 x 2
Q = torch.tensor([[2., 0.], [0., 2.]]); K = torch.tensor([[0., 0.], [1., 0.], [0., 1.]]); V = torch.tensor([[1., 1.], [6., 0.], [0., 6.]])
S = Q @ K.T / math.sqrt(2); A = soft(S)
OUT['tiny'] = {'scores': (Q @ K.T).tolist(), 'scaled': S.tolist(), 'A': A.tolist(), 'Z': (A @ V).tolist()}
print('1.', json.dumps(OUT['tiny']))

# 2. the three scores of Luong et al., for one decoder state and two source states
h = torch.tensor([1., 2.]); H = torch.tensor([[1., 0.], [0., 1.]])
Wa = torch.tensor([[2., 0.], [0., .5]]); Wc = torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.]]); va = torch.tensor([1., 1.])
sc = {'dot': H @ h, 'general': torch.stack([h @ Wa @ x for x in H]), 'concat': torch.stack([va @ torch.tanh(Wc @ torch.cat([h, x])) for x in H])}
OUT['luong'] = {k: {'scores': v.tolist(), 'shares': soft(v).tolist()} for k, v in sc.items()}
# the local window: ten source words, D = 2, aligned position 4.2, equal match scores inside the window
p, D = 4.2, 2; sig = D / 2; s = [x for x in range(1, 11) if abs(x - p) <= D]
OUT['local'] = {'places': s, 'bell': [math.exp(-(x - p) ** 2 / (2 * sig ** 2)) for x in s], 'weights': [math.exp(-(x - p) ** 2 / (2 * sig ** 2)) / len(s) for x in s]}
print('2.', json.dumps(OUT['luong']), json.dumps(OUT['local']))

# 3. a real model
name = 'Helsinki-NLP/opus-mt-en-de'
tok = MarianTokenizer.from_pretrained(name); model = MarianMTModel.from_pretrained(name, attn_implementation='eager').eval()
src = tok('The cat sat on the mat because it was tired.', return_tensors='pt')
with torch.no_grad():
    out = model.generate(**src, num_beams=1, max_new_tokens=40)
    o = model(**src, decoder_input_ids=out[:, :-1], output_attentions=True)
C = torch.stack(o.cross_attentions)[:, 0]                                     # layers, heads, German, English
en = tok.convert_ids_to_tokens(src.input_ids[0]); de = tok.convert_ids_to_tokens(out[0, 1:])
print('3.', tok.decode(out[0], skip_special_tokens=True), list(C.shape), en, de)
M = C.mean(1)                                                                 # mean of the heads, per layer
for l in range(len(M)): print('   layer', l, [(g, en[int(M[l, i].argmax())], round(M[l, i].max().item(), 2)) for i, g in enumerate(de)])
last = model.model.decoder.layers[-1].encoder_attn
OUT['real'] = {'model': name, 'english': en, 'german': de, 'translation': tok.decode(out[0], skip_special_tokens=True), 'layers': [[[round(x, 4) for x in r] for r in m] for m in M.tolist()], 'shape': list(C.shape),
               'd_model': model.config.d_model, 'heads': model.config.decoder_attention_heads}
json.dump(OUT, open('results/part1_cross.json', 'w'), indent=1)
