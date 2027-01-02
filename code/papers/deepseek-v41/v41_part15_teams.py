"""Part 15: when does a team help? (1) The derived time of a job: events with costs, arrows for who waits for whom, and the longest way through them.
(2) The same job cut into more and more pieces, when each helper needs a briefing. (3) Is the lead of the teams in Figure 10 larger than chance? Our example job and speeds."""
import math
from common import Log, save
from testlib import load

READ, WRITE = 10_000, 50          # tokens in a second: our example speeds
# name: (tokens read, tokens written, seconds of tools, who must be ready before)
JOB = {'plan': (20_000, 4_000, 18, []), 'parser': (30_000, 24_000, 117, ['plan']), 'reports': (30_000, 42_000, 237, ['plan']), 'tests': (30_000, 12_000, 57, ['plan']), 'review': (60_000, 6_000, 234, ['parser', 'reports', 'tests'])}
cost = lambda e: e[0] / READ + e[1] / WRITE + e[2]


def critical(job):
    """the longest way: each event starts when all that it waits for are ready"""
    end, via = {}, {}
    for n, e in job.items(): via[n] = max(e[3], key=end.get, default=None); end[n] = (end[via[n]] if e[3] else 0) + cost(e)
    n = max(end, key=end.get); way = [n]
    while via[way[-1]]: way.append(via[way[-1]])
    return end[max(end, key=end.get)], way[::-1]


def team(k, fixed=20, split=120, brief=4):
    """minutes for a job with 20 minutes that one agent must do alone and 120 that can be shared. The lead briefs each helper for 4 minutes, one after the other."""
    return fixed + split if k == 0 else fixed + brief * k + split / k


if __name__ == '__main__':
    log = Log('v41_part15_teams'); log(f'{"event":10}{"read":>9}{"write":>9}{"tools":>8}{"seconds":>9}   waits for'); [log(f'{n:10}{e[0]:>9,}{e[1]:>9,}{e[2]:>8}{cost(e):>9.0f}   {", ".join(e[3]) or "-"}') for n, e in JOB.items()]
    total = sum(cost(e) for e in JOB.values()); t, way = critical(JOB); log(f'one agent: {total / 60:.0f} minutes. A team: {t / 60:.0f} minutes, the way {" > ".join(way)}')
    ks = [0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24]; log('helpers ' + ''.join(f'{k:>6}' for k in ks)); log('minutes ' + ''.join(f'{team(k):>6.0f}' for k in ks))
    d = load('v41_read_curves'); a, b = 155 / 516, 105 / 515; se = math.sqrt(a * (1 - a) / 516 + b * (1 - b) / 515); log(f'ProgramBench, 8 hours: {100 * a:.2f}% against {100 * b:.2f}%, lead {100 * (a - b):.1f} points = {(a - b) / se:.1f} errors, or {(a - b) / se / 3 ** .5:.1f} if the three tries at a task always agree')
    save('v41_part15_teams', {'total': total, 'critical': t, 'way': way, 'ks': ks, 'minutes': [team(k) for k in ks], 'se': se, 'z': (a - b) / se})
