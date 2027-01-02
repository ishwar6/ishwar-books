"""Part 14: the tables of wins, losses and ties (Figure 11, Tables 9, 11, 12, 13 and 14). First we check that each row adds up and that the percentages
follow from the counts. Then we leave out the ties and ask of each total: how often does a fair coin give a gap this large or larger?
The paper prints no counts for office work, so 16 wins, 3 ties and 11 losses are an invented example with the same percentages."""
import math, os, re
from common import Log, save

HERE = os.path.dirname(os.path.abspath(__file__)); T = open(os.path.join(HERE, 'paper_v1.txt')).read(); cut = lambda a, b: T[T.index(a):T.index(b, T.index(a))]
nums = lambda t: [float(v) for v in re.findall(r'(?<![\w.-])\d+(?:\.\d+)?(?![\w.]*\w)', t.replace('%', ' '))]


def rows(t, sides=1):
    """All runs in the text of: n, wins, losses, ties with n = wins + losses + ties, followed by three percentages (twice for two sides)."""
    v, out, i = nums(t), [], 0
    while i + 7 <= len(v):
        n, good = v[i], []
        for s in range(sides):
            w = v[i + 1 + 6 * s:i + 7 + 6 * s]
            if len(w) == 6 and n > 0 and sum(w[:3]) == n and all(abs(100 * c / n - p) < .06 for c, p in zip(w, w[3:])): good.append(w[:3])
        if len(good) == sides: out.append((n, good)); i += 1 + 6 * sides
        else: i += 1
    return out


def slips(t):
    """Rows of Table 13 whose percentages fit the sum of the counts, but whose printed n is a little larger."""
    v = nums(t); return [(int(v[i]), int(sum(v[i + 1:i + 4]))) for i in range(len(v) - 12) if 0 < v[i] - sum(v[i + 1:i + 4]) <= 5 and sum(v[i + 1:i + 4]) > 50
                         and all(abs(100 * c / sum(v[i + 1:i + 4]) - q) < .006 for c, q in zip(v[i + 1:i + 4], v[i + 4:i + 7]))]


def luck(w, l):
    """How often a fair coin gives a result at least as far from half and half (both sides), without the ties."""
    n, k = int(w + l), int(max(w, l)); return min(1, 2 * sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n)


if __name__ == '__main__':
    log, res = Log('v4_part14_wins'), {'rows': {}, 'luck': {}}
    for name, a, b, s in (('Table 9', 'Table 9 | Agentic', 'Table 10 |', 1), ('Table 11', 'Table 11 | Comparative', 'Figure 14 |', 1), ('Table 12', 'Table 12 | Comparative', 'Table 13 |', 1), ('Table 13', 'Table 13 | Comparative', 'Table 14 |', 2), ('Table 14', 'Table 14 | DeepSeek', '\n58\n', 1)):
        r = rows(cut(a, b), s); res['rows'][name] = len(r); log(f'{name}: {len(r)} rows add up; the last one: {r[-1][0]:.0f} = ' + ' and '.join(' + '.join(f'{v:.0f}' for v in g) for g in r[-1][1]))
    res['slips'] = slips(cut('Table 13 | Comparative', 'Table 14 |')); log('Table 13, rows that do not: ' + ', '.join(f'{a} printed, {b} counted' for a, b in res['slips']))
    log('\n                                 wins  losses  share of wins   a fair coin: this gap or a larger one')
    for n, w, l in (('search, against V3.2', 269, 99), ('everyday writing, Gemini', 1986, 1081), ('creative writing, wishes', 1703, 1119), ('creative writing, quality', 2198, 634), ('hard writing, Opus 4.5', 90, 102), ('invented example, 16 to 11', 16, 11)):
        p = luck(w, l); res['luck'][n] = [w, l, p]; log(f'{n:30}{w:>7,}{l:>8,}{w / (w + l):>12.0%}' + (f'{p:>20.0%}' if p > .001 else f'{p:>20.0e}'))
    save('v4_part14_wins', res)
