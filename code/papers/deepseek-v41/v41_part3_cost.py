"""Part 3: how much reading costs in V4.1, in layer steps (one token through one layer). L = 40 layers, window = 128, as published.
Three ways: all layers for all new tokens, CED with an exact rebuild of the upper windows, and CED with the last 128 tokens only."""
from common import Log, save
from testlib import config

c = config('V4.1-Flash')['text_config']; L, WIN = c['num_hidden_layers'], c['sliding_window']
usual = lambda n: n * L
exact = lambda n: n * L // 2 + WIN * (L // 2) * (L // 2)      # the upper half must also pass the last 128 x 20 tokens
bounded = lambda n: n * L // 2 + WIN * (L // 2)               # only the last 128 tokens

if __name__ == '__main__':
    log, rows = Log('v41_part3_cost'), []
    log(f'{"new tokens":>11}{"all layers":>14}{"CED, exact rebuild":>21}{"share":>8}{"CED, last 128":>16}{"share":>8}')
    for n in (200, 1000, 2000, 5000, 20000, 100000, 1000000):
        u, e, b = usual(n), exact(n), bounded(n); rows.append([n, u, e, b])
        log(f'{n:>11,}{u:>14,}{e:>21,}{100 * e / u:>7.0f}%{b:>16,}{100 * b / u:>7.0f}%')
    save('v41_part3_cost', rows)
