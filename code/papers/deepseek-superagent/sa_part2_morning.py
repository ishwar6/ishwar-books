"""Our simulation, not DeepSeek's experiment: one busy morning, 300 messages, 20 of them work requests.
One session does everything, or a Router hands each task to a Worker. Model calls and work are timers.   python sa_part2_morning.py"""
from common import Log, save
from superagent_sim import SEEDS, morning, pct, run_single, run_two_level
log = Log('sa_part2_morning')
log('Our simulation: no model is called. Model calls and coding work are timers.')
m0 = morning(0); kinds = {k: sum(m['kind'] == k for m in m0) for k in ('request', 'followup', 'ci', 'chatter')}
log(f'run 0: {len(m0)} messages in 60 min: ' + ', '.join(f'{v} {k}' for k, v in kinds.items()))
D = {'one session does all': [run_single(morning(s)) for s in SEEDS],
     'Router and Workers': [run_two_level(morning(s), True) for s in SEEDS]}
log('')
log('== From a request to its result: 100 tasks = 20 tasks x 5 runs')
log(f'  {"design":<24}{"p50 min":>9}{"p95 min":>9}{"model calls/run":>17}')
out = {}
for name, runs in D.items():
    mins = [x for r in runs for x in r['minutes']]
    out[name] = dict(p50=pct(mins, .5), p95=pct(mins, .95), calls=sum(r['calls'] for r in runs) / 5, minutes=sorted(mins))
    log(f'  {name:<24}{out[name]["p50"]:9.1f}{out[name]["p95"]:9.1f}{out[name]["calls"]:17.0f}')
one = D['one session does all']; stops, last = sum(r['interrupted'] for r in one) / 5, sum(r['end'] for r in one) / 5
log(f'  the one session paused a half-done task {stops:.0f} times per run to read; its last result came at minute {last:.0f}')
work = [m['work'] / 60 for s in SEEDS for m in morning(s) if m['kind'] == 'request']
mean = sum(work) / len(work)
log('')
log('== How many Workers are needed?')
log(f'  20 requests in 44 minutes, {mean:.2f} minutes of work each: {20 / 44 * mean:.2f} Workers of work to do, on average')
log(f'  {"tasks at once":<18}{"p50 min":>9}{"p95 min":>9}')
caps = []
for c in (1, 2, 3, 4, 5, None):
    mins = [x for s in SEEDS for x in run_two_level(morning(s), True, c)['minutes']]
    caps.append([c, pct(mins, .5), pct(mins, .95)]); log(f'  {str(c or "no limit"):<18}{caps[-1][1]:9.1f}{caps[-1][2]:9.1f}')
save('sa_part2_morning', dict(kinds=kinds, designs=out, stops=stops, last=last, mean_work=mean, caps=caps))
