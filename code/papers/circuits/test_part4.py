"""Part 4: as test_part1.py. Run: python test_part4.py [folder]"""
from testlib import *


def main():
    p = Page(4, 'part-4-one-layer-models')
    p('with probability 0.83', 'falls to 0.02', f'0.5\\times4={.5 * 4:g}', f'the push is $${.1 * 4:g}$$', 'more than 700 times', 'weight 0.25', f'({.25 * 12:g}, and {6 / 12:g}.)')
    close('billions on the cards', 2 * 8 * 48262 ** 2 / 1e9, 37.3, .05); p('37.3 billion', '51.0 million'); p.printed()

    p = Page(4, 'circuits-heads-that-copy'); p('a probability of 0.83', 'by a factor of 40', 'from 0.0030 to 0.0492, 16 times higher', '0.91, 0.94 and 0.88', 'on 1,000 tokens', 'gives 0.02', 'weight 0.59', 'push of 8.18', '0.16 to the token itself and 0.26')
    close('perfect', .0492 / .0030, 16.4, .1); p(f'gives {.16 + .26:.2f} of its weight'); p.printed()

    p = Page(4, 'circuits-skip-trigram-bugs')
    for w, k in (('in', .5), ('at', .8)): p(f'\\text{{{w}}}&{k * 2:.1f}&{k * 6:.1f}')
    p(f'times {1.6 / 1.0:g}', f'0.5\\times4={.5 * 4:.1f}', f'0.8\\times6={.8 * 6:.1f}', f'{.6 * 2:g} and {.6 * 3:g}', f'{.1 * 3:g} to {.1 * 2:g}', '48{,}262^3', f'10^{{{round(math.log10(48262 ** 3))}}}', '48{,}262^2', 'with probability 0.64', 'with probability 0.32', 'has probability 0.64', 'gets probability 0.64', '0.000014', f'by {5.28:.2f} and " mind" by only 1.78', 'is 2.96', '2.96 times', '0.27 or 0.38', 'by 4.45')
    close('the ratio', 5.28 / 1.78, 2.96, .01); p.printed()

    p = Page(4, 'circuits-eigenvalues-find-copying')
    M = [[2, 1], [1, 2]]; e = eig2(M); p(f'M={mat(M)}', f'eigenvalue {e[0]:g}', f'eigenvalue {e[1]:g}', f'(3+1)/(3+1)={score(e):g}', mat([[0, 1], [1, 0]]), mat([[0, -1], [1, 0]]), '(2+1,\\;1+2)=(3,3)=3v')
    close('swap', score(eig2([[0, 1], [1, 0]])), 0, 0); close('turn', score(eig2([[0, -1], [1, 0]])), 0, 0)
    P, Q = col((1, 2, 0)), [[1, 1, 1]]; p(*(f'$${vec(r)}$$' for r in mm(P, Q)), f'QP=1+2+0={mm(Q, P)[0][0]}'); close('rank 1', sum(mm(P, Q)[i][i] for i in range(3)), 3, 0)
    p('0.0000000000004', f'the other {300 - 64} are zero', '300 tokens', f'4+1-5={4 + 1 - 5}$$', mat([[3, 1], [1, 3]]), '({:g} and {:g}, so the score is 1.)'.format(*eig2([[3, 1], [1, 3]])), '48{,}262\\times64', '64\\times48{,}262', '48,262 × 64 and 64 × 48,262', '512 × 512', 'eigenvalues 4, 1 and −5'); p.printed()

    p = Page(4, 'circuits-what-the-copy-score-says'); M = [[-1, 6], [-1, 4]]; e = eig2(M)
    p(mat(M), f'eigenvalues are {e[0]:g} and {e[1]:g}', '(-2+6,\\;-2+4)=(4,2)=2\\,(2,1)', '(-3+6,\\,-3+4)=(3,1)', 'logits $$(-1,-1)$$', f'-1+4={-1 + 4}=2+1')
    ang = math.degrees(math.acos(dot((2, 1), (3, 1)) / math.sqrt(5 * 10))); p(f'only {ang:.1f} degrees')
    s = J('part4'); row = re.findall(r'^\| (0\.\d) \| ([+−][\d.]+) \|(.*)$', p.s, re.M); close('rows of the head table', len(row), 8, 0)
    p(*(f'0.{h} {v}' for h, v in zip((0, 3, 4, 7, 6, 2, 5, 1), ('+1.00', '+1.00', '+0.97', '+0.97', '+0.91', '+0.71', '−0.37', '−0.42')) if f'0.{h} {v}' in p.s))
    flat = squash(log(4)).replace('−', '-')
    for h, v, rest in row:
        if v.replace('−', '-') not in flat: FAIL.append(f'copy score of 0.{h}: {v}')
        for x in re.findall(r'\d\.\d\d', rest):
            if x not in flat: FAIL.append(f'head {h}: {x}')
    p('within ±0.07', 'between −0.035 and +0.070', 'score is 0.97, and 96%', 'scores 0.97', 'score of 0.97', 'score 0.97 or more', '1,000 to 2,999', 'reads 1,000 tokens', 'both are 353,117', '+1.00, +1.00, +0.97, +0.91, +0.97', '(+0.71)', '(−0.42, −0.37)'); p('shows 20 random', '10 of 12 heads copy'); p.printed()
    finish(4)


if __name__ == '__main__': main()
