"""Part 11: Table 3 of the paper. What does Speciale pay, in output tokens, for each extra point over V3.2?
Accuracy in percent and output tokens in thousands, copied from the table. The price is $0.42 for a million output tokens,
the same for both models (DeepSeek's release note of 1 December 2025)."""
from common import Log, save

#        test              V3.2        Speciale     Gemini 3.0 Pro
T = {'AIME 2025':       ((93.1, 16), (96.0, 23), (95.0, 15)),
     'HMMT Feb 2025':   ((92.5, 19), (99.2, 27), (97.5, 16)),
     'HMMT Nov 2025':   ((90.2, 18), (94.4, 25), (93.3, 15)),
     'IMOAnswerBench':  ((78.3, 27), (84.5, 45), (83.3, 18)),
     'LiveCodeBench':   ((83.3, 16), (88.7, 27), (90.7, 13)),
     'GPQA Diamond':    ((82.4, 7),  (85.7, 16), (91.9, 8)),
     'HLE':             ((25.1, 21), (30.6, 35), (37.7, 15))}
RATING = ((2386, 42), (2701, 77), (2708, 22))      # Codeforces: a rating, not a percentage
PRICE = 0.42


def per_point(a, b):
    """Extra tokens for each extra point."""
    return 1000 * (b[1] - a[1]) / (b[0] - a[0])


def per_right(x):
    """Tokens spent for each right answer: tokens of one try / chance that the try is right."""
    return 1000 * x[1] / (x[0] / 100)


if __name__ == '__main__':
    log, out = Log('v32_part11_extra'), {}
    log('test             points   tokens   tokens for     tokens for one right answer')
    log('                 gained   added    each point     V3.2    Speciale   Gemini 3.0 Pro')
    for t, (v, s, g) in T.items():
        log(f'{t:16s} {s[0] - v[0]:5.1f} {s[1] - v[1]:7}k {per_point(v, s):11,.0f} {per_right(v):12,.0f} {per_right(s):9,.0f} {per_right(g):12,.0f}')
        out[t] = dict(points=s[0] - v[0], added=s[1] - v[1], per_point=per_point(v, s), right=[per_right(x) for x in (v, s, g)], ratio=s[1] / v[1])
    log(f'{"Codeforces":16s} {RATING[1][0] - RATING[0][0]:5d} {RATING[1][1] - RATING[0][1]:7}k {per_point(*RATING[:2]):11,.0f}   (rating points)')
    r = [x['ratio'] for x in out.values()] + [RATING[1][1] / RATING[0][1]]
    log(f'Speciale writes {min(r):.1f} to {max(r):.1f} times the tokens of V3.2')
    wins = sum(s[0] > g[0] for _, s, g in T.values()) + (RATING[1][0] > RATING[2][0])
    log(f'Speciale scores above Gemini 3.0 Pro on {wins} of 8 tests, and writes more tokens than it on all 8')
    log(f'output charge for one AIME answer, at ${PRICE} a million (December 2025), input not counted:')
    log(f'   V3.2 ${16_000 * PRICE / 1e6:.4f}, Speciale ${23_000 * PRICE / 1e6:.4f}')
    save('v32_part11_extra', {'rows': out, 'ratio': [min(r), max(r)], 'wins': wins, 'codeforces': per_point(*RATING[:2])})
