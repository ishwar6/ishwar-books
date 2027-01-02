"""All charts and diagrams of the series. Writes results/figs_part<N>.json. CSS classes only, no colours.
Numbers come from results/sa_*.json (our scripts) and from the essay's text and tables (marked)."""
import json, os
from figlib import svg, text, box, arrow, lines_chart, esc

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda name: json.load(open(os.path.join(HERE, 'results', name + '.json')))
out = {}
T = lambda x, y, s, c='t-note', a='start': text(x, y, s, c, a)


def hbars(title, rows, label, vmax, lab_w=230, bar_w=340, row=44, note=None):
    """rows: (label, value, text at the end, class)"""
    b = [T(20, 26, title, 't-title')]
    for i, (l, v, t, c) in enumerate(rows):
        y = 46 + i * row
        b += [T(lab_w - 10, y + 19, l, 't-note', 'end'), f'<g class="mark"><title>{esc(l)}: {esc(t)}</title><rect class="{c}" x="{lab_w}" y="{y + 3}" width="{max(2, bar_w * v / vmax):.1f}" height="24" rx="3"/></g>',
              T(lab_w + max(2, bar_w * v / vmax) + 8, y + 20, t, 't-val')]
    h = 46 + len(rows) * row
    if note: b.append(T(20, h + 14, note, 't-muted')); h += 24
    return svg(720, h + 6, label, b)


def table(title, heads, rows, xs, ws, label, h=62, classes=('box', 'box-on', 'box-2')):
    """A diagram of boxes in rows and columns. A cell is a list of lines."""
    b = [T(20, 26, title, 't-title')] + [T(x + 4, 56, t, 't-title') for x, t in zip(xs, heads)]
    for i, r in enumerate(rows):
        y = 68 + i * (h + 12)
        for j, c in enumerate(r):
            b.append(box(xs[j], y, ws[j], h, classes[min(j, len(classes) - 1)] if c else 'box', 8))
            c = c or ['not found']
            for k, l in enumerate(c): b.append(T(xs[j] + ws[j] / 2, y + h / 2 + (0 if j == 0 else 5) + (k - (len(c) - 1) / 2) * 19, l, 't-node' if j == 0 else 't-note', 'middle'))
    return svg(720, 68 + len(rows) * (h + 12), label, b)


# ---- background
r = R('sa_partb_reread')
out['b'] = {
    'reread': hbars('200 steps of work: tokens read in total', [(f'{k} session{"s" if k > 1 else ""} of {n} steps', t, f'{t / 1e6:.1f} million', 's2' if k == 1 else 's1') for k, n, _, t in r['cut']],
                    'Bars: one session reads 20.9 million tokens, two read 10.9, five 4.9, ten 2.9 and twenty 1.9 million.', 20.9e6),
    'map': table('The essay, section by section', ['Essay', 'Question', 'Page'], [
        [['§1'], ['Why is one session not enough?'], ['Part 1']], [['§2'], ['How do we split one agent?'], ['Part 2, batching in Part 8']], [['§3.1, §3.2'], ['Which message goes where?'], ['Part 3']],
        [['§3.3'], ['What does the model see?'], ['Part 4']], [['§3.4, §4'], ['How does it act early and keep talking?'], ['Part 5']], [['§5, §6'], ['How does it stay online?'], ['Part 6']],
        [['§7.1, §7.2'], ['Does it work?'], ['Parts 7 and 8']], [['§8, §9'], ['What is still open?'], ['Part 9']]], [20, 150, 480], [116, 316, 220],
        'A table of the sections of the essay, the question of each, and the page that reads it.', h=34)}

# ---- part 1
r = R('sa_part1_attention')['rows']; a, c = r['2'], r['4']; xs = [x[0] for x in a]
out['1'] = {
    'knee': lines_chart(720, 330, 'Tasks per hour for 1 to 12 sessions. With 2 minutes of care the curve bends near 5 sessions and reaches 30. With 4 minutes it bends near 3 and reaches 15.',
                        xs, [('2 min of you', [x[1] for x in a], 'l1', 's1'), ('4 min of you', [x[1] for x in c], 'l2', 's2')], 'open sessions', 'finished tasks per hour', 0, 32, [0, 10, 20, 30], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}'),
    'promises': table('Four promises and what keeps them', ['Promise', 'In our morning', 'Parts of the design'], [
        [['Continuous'], ['the font task moves from', 'chat to GitHub and back'], ['two levels (Part 2)', 'many channels (Part 5)']], [['Productive'], ['fonts and the blank page', 'at the same time'], ['two levels (Part 2)', 'full-duplex (Part 5)']],
        [['Proactive'], ['the rename bug is fixed,', 'and nobody asked'], ['events (Parts 3 and 4)', 'acting ahead (Part 5)']], [['Persistent'], ['it works on after', 'the laptop is closed'], ['cloud and database (Part 6)', 'Watchdog (Part 6)']]],
        [20, 190, 456], [150, 246, 244], 'Table. Continuous and productive: two levels and full-duplex, many-channel talk. Proactive: events and acting ahead. Persistent: cloud, database and Watchdog.')}

# ---- part 2
r = R('sa_part2_morning'); D = r['designs']; q = list(range(1, 101))


def curve(title, label, series, xl, yl, ymax, yt):
    L, TT, pw, ph = 64, 46, 470, 230; X = lambda v: L + v / 100 * pw; Y = lambda v: TT + ph - v / ymax * ph
    b = [T(20, 24, title, 't-title')] + [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{L + pw}" y2="{Y(t):.1f}"/>' + T(L - 8, Y(t) + 4, str(t), 't-tick', 'end') for t in yt]
    for t in (0, 50, 95): b.append(T(X(t), TT + ph + 20, {0: 'fastest', 50: 'middle', 95: 'p95'}[t], 't-tick', 'middle'))
    for t in (50, 95): b.append(f'<line class="grid" x1="{X(t):.1f}" y1="{TT}" x2="{X(t):.1f}" y2="{TT + ph}"/>')
    for n, v, lc in series:
        b.append(f'<polyline class="{lc}" points="' + ' '.join(f'{X(i + 1):.1f},{Y(y):.1f}' for i, y in enumerate(v)) + '"/>'); b.append(T(L + pw + 10, Y(v[-1]) + 4, n, 't-note'))
    b += [T(L + pw / 2, TT + ph + 42, xl, 't-tick', 'middle'), T(L + 4, 42, yl, 't-tick')]
    return svg(720, TT + ph + 52, label, b)


flow = [T(20, 26, 'The busy morning on two levels', 't-title')]
for i, t in enumerate(['fonts', 'rename bug', 'blank page', 'praise', 'lunch']):
    y = 46 + i * 50; flow += [box(20, y, 150, 44, 'box', 8), T(95, y + 22, t, 't-node', 'middle'), arrow(172, y + 22, 268, 145, on=True) if i < 3 else T(182, y + 27, ('a model stops it', 'code stops it')[i - 3], 't-muted')]
flow += [box(272, 104, 150, 84, 'box-on', 8), T(347, 134, 'Router', 't-node', 'middle'), T(347, 162, 'talks, recalls', 't-muted', 'middle')]
for i, t in enumerate(['Worker 1: fonts', 'Worker 2: rename', 'Worker 3: blank page']):
    y = 52 + i * 62; flow += [box(520, y, 180, 44, 'box-2', 8), T(610, y + 22, t, 't-node', 'middle'), arrow(424, 145, 516, y + 22, on=True)]
out['2'] = {
    'morning': svg(720, 300, 'Fonts, the rename bug and the blank page reach the Router. Three Workers get one task each. A model stops the praise, and code stops lunch, before the Router.', flow),
    'minutes': curve('Minutes from request to result, 100 tasks', 'Sorted times. Router and Workers stay between 2 and 5 minutes. One session climbs to 40 minutes.', [('one session', D['one session does all']['minutes'], 'l2'), ('Router and Workers', D['Router and Workers']['minutes'], 'l1')], 'tasks, sorted by time', 'minutes', 42, [0, 10, 20, 30, 40]),
    'caps': lines_chart(720, 300, 'Minutes against the number of tasks in work at once. One: 16.2 and 31.7. Two: 4.2 and 7.3. Three: 3.6 and 5.5. Four: 3.6 and 4.4. Five: 3.5 and 4.3.', [1, 2, 3, 4, 5],
                        [('p95', [x[2] for x in r['caps'][:5]], 'l2', 's2'), ('p50', [x[1] for x in r['caps'][:5]], 'l1', 's1')], 'tasks in work at once', 'minutes', 0, 34, [0, 10, 20, 30], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}')}

# ---- part 3
r = R('sa_part3_filter')['rows']; l = R('sa_part3_load'); n, p = l['no pass-through'], l['pass-through']
b = [T(20, 26, '40 messages, 10 need work', 't-title'), T(20, 46, 'bars: model calls', 't-muted')]
for i, k in enumerate(r):
    y = 60 + i * 50; calls, hit, false, miss = r[k]
    b += [T(170, y + 20, k, 't-note', 'end'), f'<rect class="s1" x="180" y="{y + 3}" width="{max(2, calls * 6.5):.0f}" height="26" rx="3"/>', T(190 + calls * 6.5, y + 21, f'{calls} calls', 't-val'), T(540, y + 21, f'{hit}/10 found, {false} false', 't-note')]
out['3'] = {'filter': svg(720, 214, 'Model alone: 40 calls, 10 of 10 found, 4 false alarms. Code alone: no calls, 10 found, 8 false alarms. Code then model: 18 calls, 10 found, no false alarms.', b),
            'load': hbars('The Router on one morning', [('decisions, no pass-through', 1, f'{n["decisions"]:.0f}', 's2'), ('decisions, pass-through', p['decisions'] / n['decisions'], f'{p["decisions"]:.0f}', 's1'),
                                                        ('read again, no pass-through', 1, f'{n["reread"]:,.0f}', 's2'), ('read again, pass-through', p['reread'] / n['reread'], f'{p["reread"]:,.0f}', 's1')],
                          'Decisions fall from 320 to 214. History read again falls from 97,761 to 44,841 units.', 1, note='Each pair has its own scale.')}

# ---- part 4
r = R('sa_part4_recall'); b = [T(20, 26, 'The larger view: how many characters of each message?', 't-title')]
W = [('first 5', 400, 's2'), ('others', 50, 's3'), ('5 to 3 before', 400, 's2'), ('2 before', 1200, 's1'), ('the message', 4000, 's1'), ('2 after', 1200, 's1'), ('3 to 5 after', 400, 's2'), ('others', 50, 's3')]
for i, (t, v, c) in enumerate(W):
    x, h = 24 + i * 87, max(3, v / 4000 * 190); b += [f'<rect class="{c}" x="{x}" y="{250 - h:.1f}" width="66" height="{h:.1f}" rx="3"/>', T(x + 33, 242 - h, f'{v:,}', 't-val', 'middle'), T(x + 33, 272, t, 't-tick', 'middle')]
b.append(T(360, 300, 'earlier  <  position in the Thread  >  later', 't-muted', 'middle'))
g = r['grow']; tot, hop = 0, []
for path, k in r['hops']: tot += k; hop.append((f'after {path}', tot))
out['4'] = {'card': svg(720, 312, 'Bars by place in the Thread: the message itself 4,000 characters, two on each side 1,200 each, others within five places and the first five 400, all others 50.', b),
            'grow': lines_chart(720, 320, 'Characters against messages in the Thread. The whole Thread reaches 122 thousand at 200 messages, the larger view 17 thousand.', [x[0] for x in g], [('whole Thread', [x[1] / 1000 for x in g], 'l2', 's2'), ('larger view', [x[2] / 1000 for x in g], 'l1', 's1')],
                                'messages in the Thread', 'thousand characters', 0, 130, [0, 40, 80, 120], xticks=[20, 50, 100, 200], fmt=lambda v: f'{v:.0f}'),
            'walk': hbars('New tokens in the window', [(t, v, f'{v:,}', 's1') for t, v in hop] + [('everything at once', r['everything'], f'{r["everything"]:,}', 's2')], 'After four reads 461 tokens. Everything at once: 9,657 tokens.', r['everything'], row=36)}

# ---- part 5
r = R('sa_part5_duplex'); a = R('sa_part5_ahead')['rows']; X = lambda s: 130 + s * 78
b = [T(20, 26, 'The same two messages, two loops', 't-title')]
for y, name, think, ans1, ans2 in ((56, 'run()', [(0, .3), (6.3, 6.6), (6.6, 6.9)], 6.6, 6.9), (176, 'start()', [(0, .3), (2, 2.3), (6.3, 6.6)], 6.6, 2.3)):
    b += [T(20, y + 24, name, 't-title'), T(20, y + 62, 'tool', 't-note'), f'<line class="axis" x1="{X(0)}" y1="{y + 34}" x2="{X(7)}" y2="{y + 34}"/>', box(X(.3), y + 46, X(6.3) - X(.3), 22, 'box', 5), T(X(3.3), y + 62, 'the slow tool runs: 6 s', 't-muted', 'middle')]
    for s, e in think: b.append(f'<rect class="s1" x="{X(s):.1f}" y="{y + 8}" width="{X(e) - X(s) - 1:.1f}" height="25" rx="2"/>')
    b += [f'<line class="l2" x1="{X(2)}" y1="{y - 2}" x2="{X(2)}" y2="{y + 34}"/>', T(X(2) - 6, y + 10, 'message 2', 't-note', 'end')]
    b += [T((X(2) + X(ans2)) / 2 if ans2 > 3 else X(ans2) + 8, y + 26, f'{"waits " if ans2 > 3 else "answered after "}{ans2 - 2:.1f} s', 't-val', 'middle' if ans2 > 3 else 'start')]
for s in range(0, 8): b.append(T(X(s), 272, f'{s} s', 't-tick', 'middle'))
out['5'] = {'timeline': svg(720, 288, 'In the blocking loop, message 2 comes at 2 seconds and is answered at 6.9. In the other loop, it is answered at 2.3. The tool runs for 6 seconds in both.', b + [T(20, 272, 'blue: model', 't-tick')]),
            'ahead': hbars('Minutes of waiting, and minutes of work for each wanted fix', [x for p_, w, s, k in a for x in ((f'{p_:.0%} wanted: people wait', s, f'{s:.1f} min, in place of 20', 's1'), ('the machine works', k, f'{k:.0f} min', 's3'))], 'The wait stays between 5.4 and 5.9 minutes. The work for each wanted fix rises from 20 to 201 minutes.', 201, row=32, bar_w=300)}

# ---- part 6
r = R('sa_part6_crash'); w = R('sa_part6_watchdog')['rows']; b = [T(20, 26, 'A worker is killed after step 6 of 10', 't-title')]
for y, m, first in ((50, 'memory', 1), (150, 'database', 7)):
    b += [T(20, y + 20, m, 't-title'), T(20, y + 42, f'{sum(r[m])} steps done', 't-muted')]
    for k in range(1, 7): b += [box(170 + (k - 1) * 42, y, 36, 30, 'box', 5), T(188 + (k - 1) * 42, y + 20, k, 't-note', 'middle')]
    b.append(T(424, y + 21, 'killed', 't-title'))
    for k in range(first, 11): b += [box(170 + (k - 1) * 42, y + 38, 36, 30, 'box-on', 5), T(188 + (k - 1) * 42, y + 58, k, 't-note', 'middle')]
out['6'] = {'parts': table('What may disappear?', ['Thing', 'What it holds', 'If its machine stops'], [[['The loop'], ['nothing that would be missed'], ['start a new one']], [['The session'], ['all that happened so far'], ['must never be lost:', 'keep it in a database']], [['The environment'], ['code, tools, private keys'], ['wait until it is back']]], [20, 190, 446], [150, 236, 254],
                           'The loop holds nothing that would be missed and can be replaced. The session must be kept in a database. The environment stays where it is, and its jobs wait.'),
            'crash': svg(720, 236, 'With notes in memory the second worker does steps 1 to 10 again, 16 steps in all. With a database it does steps 7 to 10, 10 steps in all.', b),
            'watch': lines_chart(720, 320, 'Lost minutes against the time between visits. Asking only if it is alive: 45 to 52 minutes. Asking also for progress: 1 to 30 minutes.', [x[0] for x in w], [('only "alive?"', [x[2] for x in w], 'l2', 's2'), ('also progress', [x[4] for x in w], 'l1', 's1')],
                                 'minutes between two visits', 'lost minutes, mean', 0, 60, [0, 20, 40, 60], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}')}

# ---- part 7 (numbers of the essay's table, then ours)
TAB = [('Super-agent', 12.4, 15.7), ('without pass-through', 12.6, 15.5), ('one session, neutral', 20.4, 29.5), ('one session, delegate', 13.8, 29.0)]
b = [T(20, 26, 'Minutes from request to result (DeepSeek)', 't-title')]; X = lambda v: 200 + v * 15
for i, (t, m, h) in enumerate(TAB):
    y = 52 + i * 42; b += [T(190, y + 17, t, 't-note', 'end'), f'<rect class="{"s1" if i < 2 else "s2"}" x="{X(m):.1f}" y="{y + 7}" width="{X(h) - X(m):.1f}" height="10" rx="5"/>', f'<circle class="{"s1" if i < 2 else "s2"} ring" cx="{X(m):.1f}" cy="{y + 12}" r="8"/>', T(X(m) - 14, y + 17, m, 't-val', 'end'), T(X(h) + 10, y + 17, h, 't-val')]
for v in (0, 10, 20, 30): b.append(T(X(v), 232, v, 't-tick', 'middle'))
r = R('sa_part7_tail')['rows']
out['7'] = {'results': svg(720, 244, 'p50 and p95 in minutes: Super-agent 12.4 and 15.7, without pass-through 12.6 and 15.5, neutral 20.4 and 29.5, delegation-first 13.8 and 29.0.', b),
            'tail': lines_chart(720, 320, 'p50 and p95 against the number of runs that do not delegate. p95 jumps from 4.3 to 28.1 with the first bad run, p50 goes from 3.5 to 3.7.', [x[0] for x in r], [('p95', [x[2] for x in r], 'l2', 's2'), ('p50', [x[1] for x in r], 'l1', 's1')],
                                'runs of five that do not delegate', 'minutes', 0, 40, [0, 10, 20, 30, 40], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}')}

# ---- part 8
m = R('sa_part8_batch')['rows']; r = R('sa_part8_queue')
out['8'] = {'measured': lines_chart(720, 320, 'Milliseconds against messages in one call. One call rises from 169 to 400. The work for each message, which is the call divided by its messages, falls from 169 to 13.', [x[0] for x in m], [('one call', [x[2] * 1000 for x in m], 'l2', 's2'), ('work per message', [x[2] * 1000 / x[0] for x in m], 'l1', 's1')],
                                    'messages in one call', 'milliseconds', 0, 420, [0, 100, 200, 300, 400], xlog=True, fmt=lambda v: f'{v:.0f}', right=190),
            'waits': lines_chart(720, 320, 'Mean time until the answer against messages a minute. One by one: 2.5, 2.9, 3.4, 6.9, 134.7 and 374.9 seconds. In groups: 2.5 to 6.2 seconds.', r['rates'], [('one by one', [x['mean_wait'] for x in r['off']], 'l2', 's2'), ('in groups', [x['mean_wait'] for x in r['on']], 'l1', 's1')],
                                 'messages a minute', 'seconds until the answer, mean', 0, 400, [0, 100, 200, 300, 400], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}')}

# ---- part 9
out['9'] = {'products': table('The same needs, in public words', ['Need', 'dots', 'Muse', 'Instinct'], [[['one talk,', 'many jobs'], ['background', 'agents'], ['sub-agents'], None], [['events'], ['supported', 'services'], ['relevant events'], ['late flights,', 'how: not said']], [['talk while', 'it works'], ['yes'], ['yes'], None], [['always on'], ['own cloud', 'computer'], ['own virtual', 'machine'], None], [['a check', 'before actions'], ['Auto-review'], ['Sentinel'], ['asks before', 'purchases']]],
                              [20, 195, 370, 545], [155, 155, 155, 155], 'Need by product. dots: background agents, events of supported services, talk while working, own cloud computer, Auto-review. Muse: sub-agents, relevant events, talk while working, own virtual machine, Sentinel. Instinct: late flights, and asks before purchases; nothing found for the rest.', h=54, classes=('box', 'box-on', 'box-on', 'box-on')),
            'guards': table('Two guards, two questions', ['', 'Watchdog (essay)', 'Sentinel, Auto-review'], [[['It asks'], ['Is there progress?'], ['Is this allowed?']], [['It looks at'], ['a Worker over time'], ['one action, before it happens']], [['It helps to catch'], ['an agent that is stuck'], ['an agent that goes too far']]], [20, 190, 450], [150, 240, 250], 'The Watchdog asks for progress and looks at a Worker over time. Sentinel and Auto-review ask for permission and look at one action before it happens.', h=48)}
for k, v in out.items(): json.dump(v, open(os.path.join(HERE, 'results', f'figs_part{k}.json'), 'w'), indent=1)
print(sum(len(v) for v in out.values()), 'figures')
