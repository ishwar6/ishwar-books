"""Figures for Part 4. Writes results/figs_part4.json. Numbers: results/v41_part4_share.json and results/v41_part4_recall.json."""
import json, os
from figlib import svg, text, bar_path, box, lines_chart
from testlib import load

HERE = os.path.dirname(os.path.abspath(__file__))


def ladder():
    r = load('v41_part4_share'); b = [text(20, 28, 'Bytes of global memory for each token of the text', 't-title')]; k = 430 / max(x['bytes'] for x in r)
    for i, (x, c) in enumerate(zip(r, ('s2', 's4', 's1'))):
        y = 48 + i * 62; w = x['bytes'] * k
        b += [text(20, y + 12, f"{x['name']}: {x['lists']} lists", 't-note'), f'<g class="mark"><title>{x["bytes"]:,.0f}</title><rect class="{c}" x="20" y="{y + 20}" width="{w:.1f}" height="22" rx="3"/></g>', text(28 + w, y + 36, f"{x['bytes']:,.0f} bytes", 't-strong')]
    return svg(720, 240, 'V4-Flash: 41 lists, 3,514 bytes. V4.1 if each layer had its own list: 38 lists, 10,324 bytes. V4.1 as published: 4 lists, 890 bytes.', b)


def toy():
    d = load('v41_part4_recall'); x = d['own']['steps']; name = {'own': '7 lists', 'shared': '2 lists', 'window': 'no list'}
    return lines_chart(720, 320, 'Share of right letters in the repeated piece while the models learn. ' + '; '.join(f"{name[k]}: {v['curve'][0]:.0f}% after {x[0]} steps, {v['curve'][-1]:.0f}% after {x[-1]:,} steps" for k, v in d.items()) + '.', x,
                       [(name[k], d[k]['curve'], f'l{i}', f's{i}') for k, i in (('own', 2), ('shared', 1), ('window', 4))], 'training steps', 'right letters in the repeated piece (%)', 0, 105, (0, 25, 50, 75, 100), xticks=x[1::2], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}')


json.dump({'ladder': ladder(), 'toy': toy()}, open(os.path.join(HERE, 'results', 'figs_part4.json'), 'w'), indent=1)
print('2 figures')
