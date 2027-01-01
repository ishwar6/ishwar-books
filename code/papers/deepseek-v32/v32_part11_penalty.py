"""Part 11: what does a smaller length penalty do? A pretend problem, solved by search and by algebra.
The chance to solve the problem grows with the number of thinking tokens, but each extra token helps less:
    chance(n) = 0.9 - 0.8 * exp(-n / 8000)          reward(n) = chance(n) - k * n / 10000
The curve and all its numbers are ours. The shape (gains that shrink) is the one the DeepSeek-V4.1-Flash paper assumes."""
import math
from common import Log, save

S, A, NORM = 8000, 0.8 / 8000, 10_000        # how fast the gain shrinks, the first gain per token, the reference length


def chance(n):
    return 0.9 - 0.8 * math.exp(-n / S)


def reward(n, k):
    return chance(n) - k * n / NORM          # a right answer earns points, each token costs a little


def best_length(k):
    """Method 1: try every length. Method 2: the formula."""
    tried = max(range(0, 60_001), key=lambda n: reward(n, k))
    return tried, S * math.log(A * NORM / k)


if __name__ == '__main__':
    log, rows = Log('v32_part11_penalty'), []
    log('penalty k   best length (search)   (formula)   chance to solve   points per 1,000 more tokens')
    last = None
    for k in (0.2, 0.1, 0.05, 0.025):
        n, f = best_length(k)
        gain = '' if last is None else f'{1e5 * (chance(n) - chance(last)) / (n - last):.2f}'
        log(f'{k:<11} {n:>13,}        {f:>12,.0f}   {chance(n):>12.1%}   {gain:>18}')
        rows.append([k, n, f, chance(n)]); last = n
    save('v32_part11_penalty', {'rows': rows})
