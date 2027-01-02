"""Part 2, four extra checks on the released model (they add to tx_part2_scratch.py and change nothing there).

1. Which rows of the shared table "▁cat" and "▁Katze" use.
2. The probability of the first German token with and without the bias of the output layer.
3. The length of the vector of "▁cat" after the layer norm, before and after the learned scale and shift.
4. ReLU in place of swish in the feed-forward network of encoder layer 1: does the translation change?
5. The two tables of positions hold the waves of the formula, so they are not learned numbers.
"""
import torch
from transformers import MarianMTModel, MarianTokenizer
from common import Log, save
log, R = Log('part2_checks'), {}
NAME = 'Helsinki-NLP/opus-mt-en-de'
tok = MarianTokenizer.from_pretrained(NAME); model = MarianMTModel.from_pretrained(NAME).eval()
enc = model.get_encoder(); E = model.model.shared.weight
EN, DE = 'The cat sat on the mat because it was tired.', 'Die Katze saß auf der Matte, weil sie müde war.'
ids = tok([EN], return_tensors='pt')['input_ids']; de = tok(text_target=[DE], return_tensors='pt')['input_ids']
R['rows'] = {t: tok.convert_tokens_to_ids(t) for t in ('▁cat', '▁Katze')}; log('rows:', R['rows'])
with torch.no_grad():
    out = model(input_ids=ids, labels=de, output_hidden_states=True); top = out.decoder_hidden_states[-1][0, 0]
    die = int(de[0, 0]); s = top @ E.T
    R['die'] = [torch.softmax(s, -1)[die].item(), torch.softmax(s + model.final_logits_bias[0], -1)[die].item()]
    log(f'first token {tok.convert_ids_to_tokens(die)}: probability {R["die"][0]:.4f} without the bias, {R["die"][1]:.4f} with it')
    L = enc.layers[0]; x0 = enc(input_ids=ids, output_hidden_states=True).hidden_states[0]
    y = x0 + L.self_attn(x0)[0]; ln = L.self_attn_layer_norm
    hat = (y - y.mean(-1, keepdim=True)) / torch.sqrt(y.var(-1, keepdim=True, unbiased=False) + ln.eps)
    R['len'] = [hat[0, 1].norm().item(), ln(y)[0, 1].norm().item()]
    log(f'length of "▁cat" after the layer norm: {R["len"][0]:.2f} before the scale and shift, {R["len"][1]:.2f} after')
def write(): return tok.decode(model.generate(ids, num_beams=1, max_new_tokens=40)[0], skip_special_tokens=True)
a = write(); L.activation_fn = torch.nn.ReLU(); b = write()
log('swish:', a); log('ReLU in encoder layer 1:', b); R['relu'] = [a, b]
pos = {n: p for n, p in model.named_parameters() if 'embed_positions' in n}
a = torch.arange(512.)[:, None] / 10000 ** (2 * torch.arange(256.) / 512); wave = torch.cat([a.sin(), a.cos()], -1)
R['all'], R['pos'] = sum(p.numel() for p in model.parameters()), sum(p.numel() for p in pos.values())
R['wave'] = max((p - wave).abs().max().item() for p in pos.values())
log(f'numbers {R["all"]:,}, of them {R["pos"]:,} in {len(pos)} tables of positions; largest difference from the sine and cosine formula {R["wave"]:.1e}')
save('part2_checks', R)
