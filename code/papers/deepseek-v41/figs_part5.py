"""Figures for Part 5. Writes results/figs_part5.json. Numbers: results/v41_part5_replay.json and results/v41_part5_cost.json."""
import json, os
from figlib import svg, text, bar_path
from testlib import load

HERE = os.path.dirname(os.path.abspath(__file__))


def curve():
    d = load('v41_part5_replay'); y = [v - d['exact'] for v in d['loss']]; base, k, X = 230, 190 / .03, lambda i: 110 + i * 90
    b = [text(20, 24, 'Extra loss (nats per byte), against the number of bytes that are read again', 't-title')]
    for t in (0, .01, .02, .03): b += [f'<line class="grid" x1="80" y1="{base - t * k:.1f}" x2="690" y2="{base - t * k:.1f}"/>', text(72, base - t * k + 4, f'{t:.2f}', 't-tick', 'end')]
    b.append('<path class="l1" d="M' + ' L'.join(f'{X(i)} {base - v * k:.1f}' for i, v in enumerate(y)) + '"/>')
    for i, (r, v) in enumerate(zip(d['R'], y)): b += [f'<g class="mark"><title>{r} bytes: {v:.5f}</title><circle class="s1" cx="{X(i)}" cy="{base - v * k:.1f}" r="5"/></g>', text(X(i), base + 20, str(r), 't-tick', 'middle'), text(X(i) + (18 if v > .002 else 0), base - v * k - 10, f'{v:.4f}', 't-note', 'start' if v > .002 else 'middle')]
    b += [text(X(4), base + 42, 'one window', 't-note', 'middle'), text(X(6), base + 42, 'four windows', 't-note', 'middle')]
    return svg(720, 284, '; '.join(f'{r} bytes: {v:.4f}' for r, v in zip(d['R'], y)), b)


def turns():
    r = load('v41_part5_cost')['rows']; b = [text(20, 28, 'What one turn adds to the disk of V4-Flash, by our count', 't-title')]; base, k = 232, 1.7
    for i, (n, g, w, s) in enumerate(r):
        x = 60 + i * 130; hw, hg = s * 100 * k, (1 - s) * 100 * k
        b += [f'<g class="mark"><title>windows {100 * s:.0f}%</title><rect class="s1" x="{x}" y="{base - hg:.1f}" width="80" height="{hg:.1f}"/><path class="s4" d="{bar_path(x, base - hg - hw, 80, hw)}"/></g>', text(x + 40, base + 20, f'{n:,} tokens', 't-tick', 'middle'), text(x + 92, base - hg - hw / 2 + 4, f'{100 * s:.0f}%', 't-note')]
    b += ['<rect class="s4" x="180" y="268" width="12" height="12" rx="2"/>', text(198, 279, 'two copies of the windows', 't-note'), '<rect class="s1" x="410" y="268" width="12" height="12" rx="2"/>', text(428, 279, 'global memory', 't-note')]
    return svg(720, 292, 'Share of the windows: ' + ', '.join(f'{100 * s:.0f}% for a turn of {n:,} tokens' for n, _, _, s in r), b)


json.dump({'curve': curve(), 'turns': turns()}, open(os.path.join(HERE, 'results', 'figs_part5.json'), 'w'), indent=1)
print('2 figures')
