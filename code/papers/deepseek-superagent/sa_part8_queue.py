"""Our simulation: one Router, messages at random times, with and without batching. The time of a call is a straight line
through two points of the essay (2.5 s for a batch of 1.0, 3.9 s for 2.8). Timers only.   python sa_part8_queue.py"""
from common import Log, save
from superagent_sim import CAP, PER_EXTRA, T_AT_1, call_time, sweep
log = Log('sa_part8_queue')
RATES = [1, 5, 10, 20, 30, 40]
on, off = sweep(RATES, True), sweep(RATES, False)
log(f'Our simulation: one call with b messages takes {T_AT_1} + {PER_EXTRA:.3f} x (b - 1) seconds. Arrivals for 20 minutes, 5 runs.')
log('')
log(f'  {"":>11}|{"with batching":^48}|{"one by one":>13}')
log(f'  {"per minute":>11}|{"batch":>8}{"one call":>12}{"per message":>14}{"answer":>11}   |{"answer":>10}')
for a, b in zip(on, off):
    log(f'  {a["rate"]:11d}|{a["mean_batch"]:8.2f}{a["time_per_request"]:10.2f} s{a["time_per_decision"]:12.2f} s{a["mean_wait"]:9.1f} s   |{b["mean_wait"]:8.1f} s')
rule = {}
for r in (30, 40):
    lam = r / 60; rule[r] = lam * (T_AT_1 - PER_EXTRA) / (1 - lam * PER_EXTRA)
log('')
log(f'one by one, the Router serves at most 60 / {T_AT_1} = {60 / T_AT_1:.0f} messages a minute')
log(f'in groups of at most {CAP}: {60 * CAP / call_time(CAP):.0f} messages a minute')
log('the rule for a busy Router: ' + ', '.join(f'{r} a minute: batch {b:.2f}' for r, b in rule.items()))
save('sa_part8_queue', dict(rates=RATES, on=on, off=off, rule=rule))
