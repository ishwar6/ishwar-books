"""Builds the figures of the competition entry from results/*.json and writes the content file.
Usage: python make_article.py   ->  content/competitions/google-quantum-circuit-compilation/part-1.md"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', '..', 'content', 'competitions', 'google-quantum-circuit-compilation', 'part-1.md')
T = json.load(open(os.path.join(HERE, 'results', 'trajectory.json')))


def fig_cost():
    rows = T['rows']; top = rows[0]['cost']; x0, w = 190, 380
    out = [f'<text class="t-title" x="20" y="24">Cost of the inverse square root circuit (lower is better)</text>']
    for i, r in enumerate(rows):
        y = 44 + i * 30; bw = max(3, w * r['cost'] / top)
        cls = 'box-1' if r['name'].startswith('Own') else ('waste' if r['name'].startswith('Google') else 'box-2')
        out.append(f'<text class="t-tick" x="{x0 - 10}" y="{y + 15}" text-anchor="end">{r["name"]}</text>')
        out.append(f'<rect class="{cls}" x="{x0}" y="{y}" width="{bw:.1f}" height="20" rx="3"/>')
        out.append(f'<text class="t-note" x="{x0 + bw + 8:.1f}" y="{y + 15}">{r["cost"]:,.0f}  ({r["qubits"]} qubits)</text>')
    h = 44 + len(rows) * 30 + 6
    label = 'Circuit cost: ' + '; '.join(f'{r["name"]} {r["cost"]:,.0f}' for r in rows)
    return f'<figure class="fig"><svg viewBox="0 0 760 {h}" role="img" aria-label="{label}">' + ''.join(out) + '</svg><figcaption>Each bar is the cost that the organisers\' checker printed for one circuit, after it tested all 200,540,928 shots. My generator went from 1,008,852 to 161,558 in two days. The best public circuit is at 60,076.</figcaption></figure>'


def fig_pipeline():
    steps = [('Normalise', 'fix the range'), ('Square root', 'r and rest m'), ('Divide', 'a = m / 2r'),
             ('Divide', 'u = rest / d'), ('Series', '1 - u + u² - u³'), ('Divide', 'by short d'), ('Rotate', '33 turns')]
    out = ['<text class="t-title" x="20" y="24">The seven stages of the circuit, left to right</text>']
    bw, gap, x = 96, 9, 20
    for i, (a, b) in enumerate(steps):
        out.append(f'<rect class="{"box-1" if i in (2, 3, 5) else "box"}" x="{x}" y="44" width="{bw}" height="62" rx="5"/>')
        out.append(f'<text class="t-note" x="{x + bw / 2}" y="70" text-anchor="middle">{a}</text>')
        out.append(f'<text class="t-tick" x="{x + bw / 2}" y="90" text-anchor="middle">{b}</text>')
        x += bw + gap
    out.append('<text class="t-tick" x="20" y="132">After the rotations, every stage runs again in reverse. That returns x and every helper wire to its starting value.</text>')
    return '<figure class="fig"><svg viewBox="0 0 760 146" role="img" aria-label="Seven stages: normalise, square root, a first division, a second division, a short series, a third division by a short number, and 33 rotations. Then all stages run in reverse.">' + ''.join(out) + '</svg><figcaption>The circuit never computes 1/√x in one step. It takes an integer square root, then repairs it with three divisions and a short series. The three divisions are highlighted.</figcaption></figure>'


BODY = open(os.path.join(HERE, 'part1.md')).read()
text = BODY.replace('{{FIG:cost}}', fig_cost()).replace('{{FIG:pipeline}}', fig_pipeline())
assert '\u2014' not in text, 'em dash'
for bad in ('Claude', 'ChatGPT', 'plain English'):
    assert bad not in text, bad
open(OUT, 'w').write(text)
print('wrote', os.path.normpath(OUT), len(text.split()), 'words')
