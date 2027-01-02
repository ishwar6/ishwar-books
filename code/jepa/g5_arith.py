"""The worked examples of page group 5, and one estimate of our own.
  1. L1 against L2: the best single guess for an uncertain hidden value (V-JEPA)
  2. What the "million hours" of V-JEPA 2 can really be, from Tables 1 and 9 of the paper (our estimate)
  3. 3D-RoPE on six numbers
  4. The context weight of V-JEPA 2.1
  5. The surprise of two clips
Run: python g5_arith.py   ->  results/g5_arith.json, results/g5_arith_stdout.txt"""
import numpy as np
from common import Log, save

log, res = Log('g5_arith'), {}

log('1. A hidden value is 0, 0 or 10, each as likely')
y = np.array([0., 0., 10.])
for name, guess in (('median', np.median(y)), ('mean', y.mean())):
    res[name] = {'guess': guess, 'l1': np.abs(y - guess).mean(), 'l2': ((y - guess) ** 2).mean()}
    log(f"   {name:<7} guess {guess:5.2f}   mean |error| {res[name]['l1']:.2f}   mean error^2 {res[name]['l2']:.2f}")

log('2. Hours of clips in the training of V-JEPA 2. Assumption: the weights of Table 1 are shares of the clips')
main = (12_000 + 228_000) * 3072 * 4 / 3600          # 16 frames at 4 frames per second = 4 s
cool = 12_000 * 3072 * 16 / 3600                     # 64 frames = 16 s
total = main + cool
res['hours'] = {'main': main, 'cooldown': cool, 'total': total, 'sources': {}}
log(f'   main phase {main:,.0f} h, cooldown {cool:,.0f} h, together {total:,.0f} h')
for name, w, have in (('SSv2', .056, 168), ('Kinetics', .188, 614), ('HowTo100M', .318, 134_000), ('YT-Temporal-1B', .188, 1_600_000), ('ImageNet, still', .25, None)):
    res['hours']['sources'][name] = {'weight': w, 'seen': total * w, 'have': have}
    log(f'   {name:<16} {w:5.1%}  {total * w:9,.0f} h shown' + (f'   the source has {have:,} h: {total * w / have:.2f} times' if have else ''))
res['hours']['video'] = total * 0.75
log(f'   real video without the still pictures: {total * .75:,.0f} h')

alt = total - .25 * cool * .75                        # if a still picture stays 16 frames long in the cooldown too
res['hours']['stills_16'] = alt
log(f'   if still pictures stay at 16 frames in the cooldown: {alt:,.0f} h, of which {(.25 * main + .25 * cool / 4) / alt:.1%} still; HowTo100M: {total * .318 / 134_000:.2f} times its length; YT-Temporal-1B with 1.4 million hours: {total * .188 / 1.4e6:.1%}')

log('3. 3D-RoPE: six numbers, one pair each for time, row and column; the angle is one tenth of a turn for each step')
step = 2 * np.pi / 10
def rope(v, place):
    out = np.array(v, float)
    for k, p in enumerate(place):
        a, b = out[2 * k], out[2 * k + 1]
        c, s = np.cos(step * p), np.sin(step * p)
        out[2 * k:2 * k + 2] = a * c - b * s, a * s + b * c
    return out
q = k = [1, 0, 1, 0, 1, 0]
res['rope'] = {}
for a, b in (((0, 0, 0), (0, 0, 0)), ((1, 4, 3), (0, 4, 3)), ((6, 9, 2), (5, 9, 2)), ((1, 4, 3), (1, 4, 5)), ((1, 4, 3), (4, 4, 3))):
    d = float(rope(q, a) @ rope(k, b)); res['rope'][f'{a} {b}'] = d
    log(f'   query at {a}, key at {b}: product {d:.3f}')

log('4. Context weight: 0.5 / sqrt(distance to the nearest hidden block)')
res['weight'] = {d: 0.5 / np.sqrt(d) for d in (1, 2, 4, 9)}
log('   ' + '   '.join(f'distance {d}: {w:.2f}' for d, w in res['weight'].items()))

log('5. Surprise of two clips, prediction (1, 2, 0)')
p = np.array([1, 2, 0])
res['surprise'] = {n: int(np.abs(p - np.array(t)).sum()) for n, t in (('possible', (1, 1, 0)), ('impossible', (0, 0, 3)))}
log(f"   possible {res['surprise']['possible']}, impossible {res['surprise']['impossible']}")
res['ema_half_life'] = float(np.log(.5) / np.log(.99925)); log(f"6. Slow copy, 0.99925 per step: half of it is new after {res['ema_half_life']:.0f} steps")

log('7. 3D-RoPE in the released code (src/models/utils/modules.py, rotate_queries_or_keys): the frequencies are repeated as a whole, not number by number')
def released(v, p):                                   # v: the 20 numbers of one axis, p: the position
    w = 1 / 10000 ** (np.arange(10) / 10); w = np.concatenate([w, w])
    y = np.stack([-v[1::2], v[0::2]], 1).ravel()
    return v * np.cos(w * p) + y * np.sin(w * p)
v = np.eye(20)[0]
res['released_rope'] = {p: float(released(v, p) @ released(v, p)) for p in (0, 1, 2)}
log('   query = key = (1, 0, ...), both at the same position: ' + ', '.join(f'position {p}: {x:.3f}' for p, x in res['released_rope'].items()) + '   (exact RoPE: always 1)')
log('8. V-JEPA: weights of a ViT-L, and the slow copy at the end')
res['vit_l'] = 24 * (4 + 8) * 1024 ** 2; res['ema_end'] = 0.998 + 0.002 * 90_000 / 112_500
log(f"   24 blocks, width 1,024: {res['vit_l']:,} weights in the matrices of the blocks; momentum after 90,000 of 112,500 planned steps: {res['ema_end']:.4f}")
log('9. V-JEPA 2, Figure 5 (page 8): heights of the two bars for 64 frames, read from the PDF')
from paper_shots import pdf
page = pdf('2506.09985')[7]
bars = [d['rect'] for d in page.get_drawings() if d.get('fill') and 260 < d['rect'].x0 < 280 and d['rect'].y1 > 183 and d['rect'].y1 < 184]
tick = {w[4]: (w[1] + w[3]) / 2 for w in page.get_text('words') if 245 < w[0] < 256 and 70 < w[1] < 190}
unit = (tick['0.5'] - tick['2.5']) / 2                # points for 10,000 GPU-days
days = sorted(float((r.y1 - r.y0) / unit * 1e4) for r in bars)
res['figure5'] = {'progressive': days[0], 'single': days[1], 'ratio': days[1] / days[0]}
log(f'   progressive {days[0]:,.0f}, single {days[1]:,.0f} GPU-days: a factor of {days[1] / days[0]:.1f}; the text of the paper says 8.4. {days[1]:,.0f} days are {days[1] / 365:.0f} years')
save('g5_arith', res)
