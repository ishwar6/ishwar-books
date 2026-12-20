"""SVG figures for the PLE build log. Numbers come from the run results quoted in the article.
Usage: python3 figures.py  ->  results/fig_*.html (inline <figure> blocks pasted into the article)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')

TASKS = [  # (task, baseline score, score with review gate or None)
    ('wind-diaphragm-shear', 0.090, 0.090),
    ('seismic-diaphragm-shear', 0.198, 0.200),
    ('roof-deck-design', 0.100, 0.079),
    ('lv-cable-sizing', 0.042, None),
]
QUALIFY, GOOGLE = 0.138, 0.491


def fig(svg, caption):
    return f'<figure class="fig">{svg}<figcaption>{caption}</figcaption></figure>\n'


def scores():
    W, left, right, top = 760, 200, 720, 50
    xmax = 0.6
    x = lambda v: left + (right - left) * v / xmax
    row, bar = 46, 14

    def label_x(v):  # put a value label after the qualifying line when it would cross it
        lx = x(v) + 6
        return x(QUALIFY) + 6 if lx < x(QUALIFY) + 4 < lx + 40 else lx
    H = top + row * len(TASKS) + 70
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Scores on four dev tasks, before and with the review gate, against the 0.138 qualifying line and Google\'s 0.491 sample mean.">']
    s.append(f'<text class="t-title" x="20" y="24">Score out of 1, four dev tasks on gpt-5.4-mini</text>')
    base_y = top + row * len(TASKS)
    for i in range(7):
        v = i / 10
        s.append(f'<line class="grid" x1="{x(v):.1f}" y1="{top - 8}" x2="{x(v):.1f}" y2="{base_y}"/>')
        s.append(f'<text class="t-tick" x="{x(v):.1f}" y="{base_y + 18}" text-anchor="middle">{v:.1f}</text>')
    for k, (name, b, r) in enumerate(TASKS):
        y = top + row * k
        s.append(f'<text class="t-tick" x="{left - 10}" y="{y + 18}" text-anchor="end">{name}</text>')
        s.append(f'<g class="mark"><title>baseline: {b:.3f}</title><rect class="s1" x="{left}" y="{y + 4}" width="{x(b) - left:.1f}" height="{bar}" rx="2"/></g>')
        s.append(f'<text class="t-tick" x="{label_x(b):.1f}" y="{y + 15}">{b:.3f}</text>')
        if r is None:
            s.append(f'<text class="t-tick" x="{left + 6}" y="{y + 33}">no result (API credit ran out)</text>')
        else:
            s.append(f'<g class="mark"><title>with review gate: {r:.3f}</title><rect class="s2" x="{left}" y="{y + 4 + bar + 3}" width="{x(r) - left:.1f}" height="{bar}" rx="2"/></g>')
            s.append(f'<text class="t-tick" x="{label_x(r):.1f}" y="{y + 32}">{r:.3f}</text>')
    for v, label in ((QUALIFY, 'qualifying line 0.138'), (GOOGLE, "Google's sample, 0.491 mean")):
        s.append(f'<line class="long" x1="{x(v):.1f}" y1="{top - 10}" x2="{x(v):.1f}" y2="{base_y}"/>')
        s.append(f'<text class="t-note" x="{x(v) + 6:.1f}" y="{top - 14}">{label}</text>')
    ly = base_y + 44
    s.append(f'<rect class="s1" x="{left}" y="{ly - 10}" width="14" height="10" rx="2"/><text class="t-tick" x="{left + 20}" y="{ly}">baseline harness</text>')
    s.append(f'<rect class="s2" x="{left + 170}" y="{ly - 10}" width="14" height="10" rx="2"/><text class="t-tick" x="{left + 190}" y="{ly}">with the review gate</text>')
    s.append('</svg>')
    return fig(''.join(s), "Scores on the four dev tasks I ran first. The review gate made no real difference. "
               "Both reference lines are means over many tasks, so they are a guide, not a per-task target.")


def wind():
    W, left, right = 760, 20, 740
    x = lambda v: left + (right - left) * v
    earned, missed, gate = 0.090, 0.400 - 0.090, 0.600
    H = 190
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Wind task: 0.090 earned, 0.310 lost on failed constraints, 0.600 lost because a hard safety check failed.">']
    s.append('<text class="t-title" x="20" y="24">Where the wind task\'s points went (1.0 possible per item)</text>')
    y, h = 48, 46
    s.append(f'<rect class="box-1" x="{x(0):.1f}" y="{y}" width="{x(earned) - x(0):.1f}" height="{h}" rx="3"/>')
    s.append(f'<rect class="box" x="{x(earned):.1f}" y="{y}" width="{x(earned + missed) - x(earned):.1f}" height="{h}" rx="3"/>')
    s.append(f'<rect class="waste" x="{x(0.4):.1f}" y="{y}" width="{x(1.0) - x(0.4):.1f}" height="{h}" rx="3"/>')
    s.append(f'<text class="t-note" x="{(x(0.4) + x(1.0)) / 2:.1f}" y="{y + 28}" text-anchor="middle">0.600 lost: a hard safety check failed, so G = 0</text>')
    s.append(f'<text class="t-note" x="{(x(earned) + x(0.4)) / 2:.1f}" y="{y + 28}" text-anchor="middle">0.310 lost: failed checks</text>')
    for v in (0, 0.4, 1.0):
        s.append(f'<line class="axis" x1="{x(v):.1f}" y1="{y + h + 2}" x2="{x(v):.1f}" y2="{y + h + 9}"/>')
        s.append(f'<text class="t-tick" x="{x(v):.1f}" y="{y + h + 24}" text-anchor="{"start" if v == 0 else "end" if v == 1 else "middle"}">{v:.1f}</text>')
    s.append(f'<text class="t-tick" x="20" y="{y + h + 56}">Earned 0.090 = 0.4 × 0.226 (share of checks passed). The design was cheap: 95% cost efficiency, but none of it was paid.</text>')
    s.append(f'<text class="t-tick" x="20" y="{y + h + 76}">The 0.4 share rewards passing checks. The 0.6 share pays for a cheap design only when every hard check passes.</text>')
    s.append('</svg>')
    return fig(''.join(s), 'The scoring rule applied to my first run of the wind task. One failed safety check '
               'removed the larger share of the score in all seven wind scenarios.')


def time_used():
    W, left, right = 760, 20, 740
    used, total = 20, 360
    x = lambda v: left + (right - left) * v / total
    H = 130
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="The agent used 20 of 360 minutes before it stopped.">']
    s.append('<text class="t-title" x="20" y="24">Time used on the wind task</text>')
    y, h = 44, 30
    s.append(f'<rect class="box" x="{x(0):.1f}" y="{y}" width="{x(total) - x(0):.1f}" height="{h}" rx="3"/>')
    s.append(f'<rect class="box-1" x="{x(0):.1f}" y="{y}" width="{x(used) - x(0):.1f}" height="{h}" rx="3"/>')
    s.append(f'<text class="t-note" x="{x(used) + 10:.1f}" y="{y + 20}">used 20 min, then said it was done</text>')
    for v in (0, 60, 120, 180, 240, 300, 360):
        s.append(f'<text class="t-tick" x="{x(v):.1f}" y="{y + h + 20}" text-anchor="{"start" if v == 0 else "end" if v == 360 else "middle"}">{v} min</text>')
    s.append('</svg>')
    return fig(''.join(s), 'The task allows 6 hours. The agent stopped after 20 minutes, without checking its own numbers.')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (('scores', scores), ('wind', wind), ('time', time_used)):
        open(os.path.join(OUT, f'fig_{name}.html'), 'w').write(fn())
        print('wrote', f'results/fig_{name}.html')
