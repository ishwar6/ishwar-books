"""Part 1: every worked number again, and every measured number against the saved output. Run: python test_part1.py [folder]"""
from testlib import *


def main():
    p = Page(1, 'part-1-the-residual-stream'); W, b, x = [[2, 1], [0, 3]], (1, -1), (4, 5)
    wx = [r[0] for r in mm(W, col(x))]; y = [u + v for u, v in zip(wx, b)]
    p(f'$$W={mat(W)}$$, $$b={vec(b)}$$ and $$x={vec(x)}$$', f'W x+b&={vec(wx)}+{vec(b)}', f'&={vec(y)}', f'{mat([r + [c] for r, c in zip(W, b)])}{mat(col((*x, 1)))}={mat(col(y))}')
    p('December 2021', '48,262 tokens; GPT-2 has 50,257', f'2 × 768 × 3,072 = {2 * 768 * 3072 / 1e6:.1f} million', '52 million', 'A change of 0.00008', 'by more than 0.00008', 'four 768 × 768')
    W, b, x = [[1, 2], [0, 1]], (3, 0), (1, 1); y = [dot(r, x) + c for r, c in zip(W, b)]
    p(f'$$W={mat(W)}$$, $$b={vec(b)}$$ and $$x={vec(x)}$$', vec(y)); p('same 31-token prompt'); p.printed()

    p = Page(1, 'circuits-the-model-in-four-equations')
    l = [0, 2, 1, 0]; e = [math.exp(v) for v in l]; s = softmax(l)
    p(vec(l), f'e^2={e[1]:.3f}', f'e^1={e[2]:.3f}', f'add up to {sum(e):.3f}', f'Dividing each by {sum(e):.3f}', f'{s[0]:.3f}', f'{s[1]:.3f}', f'{s[2]:.3f}')
    l = [0, 0, 0, 2]; p(vec(l), f'{math.exp(2):.3f}/{sum(map(math.exp, l)):.3f}={softmax(l)[3]:.3f}', 'n_\\text{vocab}=48{,}262', '512\\times48{,}262', '48{,}262\\times512', '48,262'); p(f'that {49420288 / 52094086:.0%} of', f'hold {49420288 / 52094086:.0%} of', 'this is position 31'); p.printed()

    p = Page(1, 'circuits-the-stream-is-a-sum'); m = re.findall(r'^  (\S.*?) {2,}(?:[\d.]+)? +([+-][\d.]+)$', log(1), re.M)
    close('shares of the logit of ley', sum(float(v) for _, v in m), 20.645, .005)
    D = dict(m); p('20.65', f"{float(D['head 1.6']):.2f}", f"{float(D['embedding W_E t']):.2f}", 'about 2.7 each', '0.0000024', 'by more than 0.0001')
    p('(0,0,0,2)^\\top$$' if '(0,0,0,2)^\\top$$' in p.s else '(0,0,0,2)', f'2\\times(-0.4)={2 * -.4:g}', f'2{2 * -.4:g}={2 - .8:g}', '(-0.4,0,0)'); p(f'1+1+8+1+8+1={1 + 1 + 8 + 1 + 8 + 1}$$', 'its 20 pieces', 'The 20 pieces', 'into 21 shares', 'of the 20 pieces', 'that is 20 pieces', 'by 90 degrees'); p.printed()

    p = Page(1, 'circuits-virtual-weights-and-bandwidth')
    p('a=0.7', f'&={2 * 1}\n', f'{2 * .7:g}', f'{16 * 64:,} numbers', f'{144 * 64 + 12 * 3072:,} numbers', f'at {46080 / 768:.0f} times', '"100 times"', 'needs 360 of 512', '25 × 4', f'has 6 × 4 = {6 * 4} times', 'needs 558 of 768', '3,072 per layer', 'lanes 300 to 310', '100 people', '48,262'); p('lanes 1 to 10, and', 'reads lanes 1 to 10', 'stream: 60 times', 'computes 60 times', '50-layer model', 'To keep 90%'); p.printed()

    p('(3,5,-3)', f'$$3+0-3={dot((1, 0, 1), (3, 5, -3))}$$')
    p = Page(1, 'circuits-zero-layers-a-table-of-word-pairs')
    E, U = [[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], [[0, 0, 1], [2, 0, 0], [1, 0, 0], [0, 2, 0]]
    p(mat(E), mat(U), *(f'{w}: [' + ', '.join(f'{v:.1f}' for v in r) + ']' for w, r in zip(('the', 'cat', 'dog', 'sat'), mm(U, E))))
    p(f'\\log(2/3)={math.log(2 / 3):.3f}', f'\\log(1/3)={math.log(1 / 3):.3f}', 'nine-word text')
    p('(0,2,1,0)', f'48{{,}}262^2\\approx{48262 ** 2 / 1e9:.2f}$$ billion', 'approximate 2.33 billion', '{48{,}262\\times512}', '{512\\times48{,}262}', '{48{,}262\\times48{,}262}', 'of the 48,262', 'Over 2,000 ordinary tokens', f'{.988:.1%} of the time'); p('about 15 seconds', '33 other tokens', '33,197 tokens'); p.printed()
    finish(1)


if __name__ == '__main__': main()
