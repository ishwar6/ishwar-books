"""Background: the same day of an agent at five prices of DeepSeek's API. Dollars for a million tokens: input that hits the cache, input that misses it, output.
The prices come from DeepSeek's price page on the given dates. The day is our example: 18 million hits, 2 million misses, 1 million written. List prices, without the 75% discount on V4-Pro."""
from common import Log, save

PRICES = [('1 Dec 2025', 'V3.2', 0.028, 0.28, 0.42), ('24 Apr 2026', 'V4-Flash', 0.028, 0.14, 0.28), ('26 Apr 2026', 'V4-Flash', 0.0028, 0.14, 0.28),
          ('24 Apr 2026', 'V4-Pro, list price', 0.145, 1.74, 3.48), ('26 Apr 2026', 'V4-Pro, list price', 0.0145, 1.74, 3.48)]
DAY = (18, 2, 1)
bill = lambda p: sum(a * b for a, b in zip(DAY, p))

if __name__ == '__main__':
    log, rows = Log('v4_partb_prices'), []
    log('from          model                    hit   miss   output   our day')
    for date, name, *p in PRICES:
        log(f'{date:13s} {name:20s} {p[0]:7.4f} {p[1]:6.2f} {p[2]:8.2f} {"$" + format(bill(p), ".2f"):>9}')
        rows.append([date, name, *p, bill(p)])
    save('v4_partb_prices', {'rows': rows})
