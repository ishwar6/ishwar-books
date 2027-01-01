"""Background page: what one day of an agent costs at each price that DeepSeek's API has had, from V3 to V4.1-Flash.
Prices: dollars for a million tokens (input from the cache, new input, output), from DeepSeek's release notes and price pages.
The day is a made-up example: 2 million tokens of new input, 18 million from the cache, 1 million of output."""
from common import Log, save

PRICES = [('8 Feb 2025', 'V3', 0.07, 0.27, 1.10), ('5 Sep 2025', 'V3.1', 0.07, 0.56, 1.68), ('29 Sep 2025', 'V3.2-Exp', 0.028, 0.28, 0.42),
          ('24 Apr 2026', 'V4-Flash', 0.028, 0.14, 0.28), ('10 Sep 2026', 'V4.1-Flash, peak', 0.006, 0.30, 1.20)]
DAY = (18, 2, 1)                                   # millions of tokens: from the cache, new, written


def bill(hit, miss, out, day=DAY):
    return day[0] * hit + day[1] * miss + day[2] * out


if __name__ == '__main__':
    log, rows = Log('v32_partb_prices'), []
    log('from          model              cached    new   output   our day')
    for date, name, *p in PRICES:
        log(f'{date:13s} {name:17s} {p[0]:7.3f} {p[1]:6.2f} {p[2]:8.2f} {"$" + format(bill(*p), ".2f"):>9}')
        rows.append([date, name, *p, bill(*p)])
    a, b = PRICES[1][2:], PRICES[2][2:]
    log('cut from V3.1 to V3.2-Exp: ' + ', '.join(f'{n} {1 - y / x:.0%}' for n, x, y in zip(('cached', 'new', 'output'), a, b)) + f'; our day {1 - bill(*b) / bill(*a):.0%}')
    save('v32_partb_prices', {'rows': rows})
