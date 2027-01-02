"""Part 3: as test_part1.py. Run: python test_part3.py [folder]"""
from testlib import *


def main():
    E, U, OV, A = [[1, 0, 1], [0, 1, 1]], [[1, 0], [0, 1], [0, 0]], [[0, 1], [1, 0]], [[1, 0], [.5, .5]]
    direct, head = mm(U, E), mm(U, mm(OV, E)); c = lambda M, j: [r[j] for r in M]
    def run(text):                          # logits at position 2 of a two-token text
        i, j = ('abc'.index(t) for t in text)
        d = c(direct, j); h = [.5 * a + .5 * b for a, b in zip(c(head, i), c(head, j))]; return d, h, [a + b for a, b in zip(d, h)]
    p = Page(3, 'part-3-paths-through-the-model')
    p(f'0.5\\times{vec(c(head, 0))}+0.5\\times{vec(c(head, 1))}={vec(run("ab")[1])}', '0.000026', '512-number vectors')
    d, h, s = run('bb'); p(f'(Direct: $${vec(d)}$$. Head: $${vec(h)}$$. Sum: $${vec(s)}$$.)'); p.printed()

    p = Page(3, 'circuits-the-paths-of-a-real-model')
    p('0.000021', 'about 0.37', '0.15', '0.43', f'0.370\\times12.15$$, about {.370 * 12.15:.1f}', f'0.5\\times12.15={.5 * 12.15:g}', '+12.15', '+4.497'); close('share of tea', .370 * 12.15, 4.497, .005)
    terms = [float(v) for v in re.findall(r'^  (?:direct|head|heads|biases)[^\n+-]*? {3,}([+-]\d+\.\d+)', log(3), re.M)]
    close('the terms of the logit of tea', sum(terms[:12]), 20.128, .01); p(f'vote, {100 * 4.497 / 5.465:.0f}%,'); p.printed()

    p = Page(3, 'circuits-freeze-the-attention')
    ab, cb = run('ab')[2], run('cb')[2]; p(vec(c(head, 2)), vec(c(head, 0)), vec([b - a for a, b in zip(ab, cb)]) if vec([b - a for a, b in zip(ab, cb)]) in p.s else '0.5')
    p('0.000044', '0.000029', '0.000027'); p('by up to 17.', 'reaches 17 for sums and 27 for', 'it failed by up to 17', 'errors are 20 and 35', 'they are 9 and 16', f'9\\times9={9 * 9}', 'all 81 path', 'give 81 paths'); p.printed()
    finish(3)


if __name__ == '__main__': main()
