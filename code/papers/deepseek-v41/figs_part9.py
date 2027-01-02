"""Figures for Part 9. Writes results/figs_part9.json. Numbers: results/v41_part9_{sinkhorn,train}.json."""
import json, os
from figlib import svg, text, bar_path
from testlib import load

HERE = os.path.dirname(os.path.abspath(__file__))


def rules():
    d = load('v41_part9_train'); best = {k: min(v['loss']) for k, v in d.items()}; lo = int(min(best.values()) * 10) / 10 - .1; k = 330 / (max(best.values()) - lo)
    b = [text(20, 28, f'Best test loss of each rule (shorter is better). The scale starts at {lo:.1f}', 't-title')]
    for i, (n, v) in enumerate(best.items()):
        y = 48 + i * 54; w = (v - lo) * k; b += [text(200, y + 15, n.split(' (')[0], 't-strong', 'end'), text(200, y + 32, f"stores {d[n]['stored'] / 1e6:.1f} million numbers", 't-tick', 'end'), f'<g class="mark"><title>{v:.3f}</title><path class="{"s1" if "Sink" in n else "s2"}" d="{bar_path(212, y, w, 32, True)}"/></g>', text(222 + w, y + 22, f'{v:.3f}', 't-strong')]
    return svg(720, 216, '; '.join(f'{n}: {v:.3f}' for n, v in best.items()), b)


def heads():
    d = load('v41_part9_sinkhorn')['heads']; b = [text(20, 28, 'Size of the step for two attention heads, compared with head 1', 't-title')]
    for i, (k, n) in enumerate((('before', 'the raw update'), ('one', 'one Muon for both'), ('two', 'one Muon for each'))):
        x = 50 + i * 225; p, q = d[k]; b.append(text(x + 70, 250, n, 't-strong', 'middle'))
        for j, v in enumerate((p / p, q / p)): h = max(2, v * 150); b += [f'<g class="mark"><title>{v:.2f}</title><path class="{("s1", "s2")[j]}" d="{bar_path(x + 10 + j * 64, 210 - h, 54, h)}"/></g>', text(x + 37 + j * 64, 204 - h, f'{v:.2f}', 't-note', 'middle'), text(x + 37 + j * 64, 228, f'head {j + 1}', 't-tick', 'middle')]
    return svg(720, 264, '; '.join(f'{k}: head 2 has {q / p:.2f} of head 1' for k, (p, q) in d.items()), b)


json.dump({'rules': rules(), 'heads': heads()}, open(os.path.join(HERE, 'results', 'figs_part9.json'), 'w'), indent=1)
print('2 figures')
