"""Figures for Part 8. Writes results/figs_part8.json. CSS classes only, no colours. Numbers: results/v32_part8_*.json."""
import json, os
from figlib import svg, text, box, bar_path, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part8_{n}.json')))


def turns():
    """What the model reads at each request, under the R1 rule and under the V3.2 rule."""
    def stack(x, y, items, cols):
        b = []
        for i, (t, c) in enumerate(items):
            gone = c == 'gone'
            b.append(f'<rect class="{"cell-masked" if gone else c}" x="{x}" y="{y + i * 25}" width="150" height="21" rx="4"/>')
            b.append(text(x + 75, y + i * 25 + 15, t, 't-muted' if gone else 't-note', 'middle'))
        return b
    T, C, R = 'box-1', 'box', 'box-3'
    def req(keep, n):
        it = [('question 1', 'box')]
        for k in (1, 2):
            if n > k or n == 4:
                show = keep and n < 4
                it += [(f'thought {k}' if show else f'thought {k}: gone', T if show else 'gone'), (f'call {k}: ' + ('diary' if k == 1 else 'teapot'), C), (f'result {k}: ' + ('blue teapot' if k == 1 else 'the key'), R)]
        if n == 4:
            it += [('thought 3: gone', 'gone'), ('answer 1', C), ('question 2', 'box')]
        return it
    b = []
    for r, (title, keep) in enumerate([('The R1 rule: throw old thoughts away at every new message', False), ('The V3.2 rule: throw them away only at a new user message', True)]):
        y = 26 + r * 310
        b.append(text(12, y, title, 't-title'))
        for n, name in enumerate(['request 1.1', 'request 1.2', 'request 1.3', 'request 2.1'], 1):
            x = 12 + (n - 1) * 178
            b.append(text(x + 75, y + 26, name, 't-strong', 'middle'))
            b += stack(x, y + 36, req(keep, n), None)
    return svg(720, 600, 'What the model reads at four requests. Under the R1 rule no old thought is ever there. Under the V3.2 rule, request 1.2 has thought 1, '
               'request 1.3 has thoughts 1 and 2, and request 2.1 has none. Calls and results are always there.', b)


def written():
    r = load('rules')['rows']; r = [x for x in r if x[0] <= 10]
    return lines_chart(720, 330, 'Thinking tokens written for one question. Dropping each time: 1,500 at 1 call, 3,400 at 3, 13,200 at 10. Keeping: 800, 1,000 and 1,700.',
                       [x[0] for x in r], [('dropped', [x[1] for x in r], 'l2', 's2'), ('kept', [x[4] for x in r], 'l1', 's1')],
                       'tool calls for one question', 'thinking tokens written', 0, 14000, [0, 3500, 7000, 10500, 14000], fmt=lambda v: f'{v:,.0f}', right=150)


def rethink():
    d = load('rethink'); top = 900
    b = [text(20, 26, 'How much did the model think after the first result?', 't-title')]
    X = lambda v: 150 + 530 * v / top
    for t in range(0, top + 1, 300):
        b += [f'<line class="grid" x1="{X(t):.1f}" y1="44" x2="{X(t):.1f}" y2="196"/>', text(X(t), 214, f'{t}', 't-tick', 'middle')]
    import statistics as st
    for i, (p, q) in enumerate(zip(d['kept']['tokens'], d['dropped']['tokens'])):
        o = (i % 5 - 2) * 8
        b.append(f'<line class="grid" x1="{X(p):.1f}" y1="{82 + o}" x2="{X(q):.1f}" y2="{156 + o}"/>')
    for r, (k, name, c) in enumerate([('kept', 'thoughts kept', 's1'), ('dropped', 'thoughts dropped', 's2')]):
        y = 82 + r * 74
        b.append(text(140, y + 4, name, 't-note', 'end'))
        for i, v in enumerate(d[k]['tokens']):
            b.append(f'<g class="mark"><title>{v} tokens</title><circle class="{c} ring" cx="{X(v):.1f}" cy="{y + (i % 5 - 2) * 8}" r="5"/></g>')
        m = st.median(d[k]['tokens'])
        b += [f'<line class="{c.replace("s", "l")}" x1="{X(m):.1f}" y1="{y - 27}" x2="{X(m):.1f}" y2="{y + 27}" style="stroke-width:3"/>', text(X(m) + 6, y - 24, f'median {m:.0f}', 't-strong')]
    b.append(text(415, 236, 'tokens of thinking (Qwen3-0.6B, at most 900)', 't-tick', 'middle'))
    return svg(720, 248, f'Dots for {d["pairs"]} tries. Median thinking at turn 2 with the old thoughts kept is {st.median(d["kept"]["tokens"]):.0f} tokens, and with them dropped {st.median(d["dropped"]["tokens"]):.0f} tokens.', b)


def cold():
    c = load('cold')['curves']; xs = list(range(0, 1501, 50))
    L, T, pw, ph = 60, 40, 520, 230
    X, Y = lambda v: L + pw * v / 1500, lambda v: T + ph - ph * v
    b = [text(20, 22, 'Our toy: how a rare habit becomes common', 't-title')]
    for t in (0, .25, .5, .75, 1):
        b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{L + pw}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, f'{t:.0%}', 't-tick', 'end')]
    for t in (0, 500, 1000, 1500):
        b.append(text(X(t), T + ph + 20, f'{t:,}', 't-tick', 'middle'))
    for k, lab, lc, dc, ly in [('0.05', 'start 5%', 'l3', 's3', 56), ('0.01', 'start 1%', 'l1', 's1', 78), ('0.001', 'start 0.1%', 'l2', 's2', 122), ('0.0', 'start 0%', 'l4', 's4', 266)]:
        v = c[k][:len(xs)]
        b.append(f'<polyline class="{lc}" points="' + ' '.join(f'{X(x):.1f},{Y(p):.1f}' for x, p in zip(xs, v)) + '"/>')
        b += [f'<rect class="{dc}" x="{L + pw + 14}" y="{ly - 9}" width="10" height="10" rx="2"/>', text(L + pw + 30, ly, lab, 't-note')]
    b += [f'<line class="axis" x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}"/>', text(L + pw / 2, T + ph + 42, 'steps of practice, 16 tries in each', 't-tick', 'middle')]
    return svg(720, 322, 'Four curves. A model that starts at 5 percent or 1 percent learns the habit in under 200 steps. One that starts at 0.1 percent has an average chance of about 48 percent after 1,100 steps, and above 90 percent after 1,400. One that starts at zero never learns it.', b)


F = {'turns': turns(), 'written': written(), 'rethink': rethink(), 'cold': cold()}
json.dump(F, open(os.path.join(HERE, 'results', 'figs_part8.json'), 'w'), indent=1)
print(len(F), 'figures')
