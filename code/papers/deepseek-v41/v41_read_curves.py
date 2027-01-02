"""Reads the points of Figures 9, 10, 11 and 12 from the paper's PDF. These figures are vector drawings: every dot is a small circle with exact
coordinates, and the numbers on the axes give the scale. So we do not guess from a picture. Writes results/v41_read_curves.json."""
import pymupdf as fitz
from common import Log, save
from paper_shots import SAM, pdf

EFFORT = {'25': 25, '40': 40, '60': 60, '80': 80, '100': 100}


def num(t):
    try: return float(t)
    except ValueError: return None


def fit(pairs):
    """straight line value = a * place + b through the labels of one axis (least squares)"""
    n = len(pairs); mx = sum(p for p, _ in pairs) / n; mv = sum(v for _, v in pairs) / n
    a = sum((p - mx) * (v - mv) for p, v in pairs) / sum((p - mx) ** 2 for p, _ in pairs)
    return lambda p: a * (p - mx) + mv


def panels(page):
    words = [(w[4], (w[0] + w[2]) / 2, (w[1] + w[3]) / 2) for w in page.get_text('words')]
    draw = page.get_drawings()
    frames = [d['rect'] for d in draw if d['type'] == 'f' and len(d['items']) == 1 and 40 < d['rect'].width < 200 and 30 < d['rect'].height < 120]
    out = []
    for f in frames:
        near = lambda lo, hi: [(y, num(t)) for t, x, y in words if lo < x < hi and f.y0 - 6 < y < f.y1 + 6 and num(t) is not None]
        left, right = near(f.x0 - 16, f.x0), near(f.x1, f.x1 + 20)
        xt = [(x, t) for t, x, y in words if f.y1 < y < f.y1 + 10 and f.x0 - 2 < x < f.x1 + 1]
        dots = [d for d in draw if len(d['items']) == 8 and all(i[0] == 'c' for i in d['items']) and f.x0 <= (d['rect'].x0 + d['rect'].x1) / 2 <= f.x1 and f.y0 - 1 <= (d['rect'].y0 + d['rect'].y1) / 2 <= f.y1 + 1]
        mid = lambda d: ((d['rect'].x0 + d['rect'].x1) / 2, (d['rect'].y0 + d['rect'].y1) / 2)
        out.append({'frame': f, 'left': left, 'right': right, 'x': xt, 'full': sorted(mid(d) for d in dots if d['fill'] != (1, 1, 1)), 'open': sorted(mid(d) for d in dots if d['fill'] == (1, 1, 1))})
    return out


if __name__ == '__main__':
    log, res, doc = Log('v41_read_curves'), {}, pdf(SAM)
    for fig, page, names in (('9', 34, ['reasoning', 'DeepSWE', 'Terminal-Bench']), ('11', 48, ['DeepSWE, framework 1', 'DeepSWE, Minimal', 'DeepSWE, mini-SWE', 'Terminal-Bench, framework 1', 'Terminal-Bench, Minimal', 'Terminal-Bench, mini-SWE']),
                             ('12', 49, ['AIME 2026', 'Apex 2025 Shortlist', 'GPQA Diamond', 'HLE-Text', 'IMO-AnswerBench', 'LiveCodeBench', 'MathArena Apex 2025', 'SimpleQA-Verified'])):
        ps = sorted(panels(doc[page]), key=lambda p: (round(p['frame'].y0 / 20), p['frame'].x0))
        assert len(ps) == len(names), (fig, len(ps))
        for name, p in zip(names, ps):
            X, L, R = fit([(x, EFFORT[t]) for x, t in p['x'] if t in EFFORT]), fit(p['left']), fit(p['right'])
            res[f'{fig}: {name}'] = {'effort': [round(X(x)) for x, _ in p['full']], 'score': [round(L(y), 1) for _, y in p['full']], 'tokens': [round(R(y), 1) for _, y in p['open']]}
    ps = sorted(panels(doc[35]), key=lambda p: p['frame'].x0)
    for name, p, hours in (('10: ProgramBench', ps[0], [1, 2, 4, 8, 12]), ('10: FrontierSWE v2', ps[1], [1, 2, 4, 8, 20])):
        L = fit(p['left']); res[name] = {'hours': hours, 'teams': [round(L(y), 1) for _, y in p['full']], 'single': [round(L(y), 1) for _, y in p['open']]}
    for k, v in res.items(): log(k); [log('   ', f'{a:7}', *[f'{x:>6}' for x in b]) for a, b in v.items()]
    save('v41_read_curves', res)
