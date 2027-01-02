"""Our simulation, not DeepSeek's experiment: what the Router has to read, with and without pass-through, on the busy morning of Part 2.
No model is called; model calls and work are timers.   python sa_part3_load.py"""
from common import Log, save
from superagent_sim import SEEDS, morning, pct, run_two_level
log = Log('sa_part3_load')
log('Our simulation: no model is called. 5 mornings with 300 messages each.')
log('Decisions and history: mean of one morning. p50 and p95: all 100 tasks together.')
log('')
log(f'  {"":<22}{"Router decisions":>18}{"history read again":>20}{"p50 min":>9}{"p95 min":>9}')
out = {}
for name, direct in (('no pass-through', False), ('pass-through', True)):
    R = [run_two_level(morning(s), direct) for s in SEEDS]; mins = [x for r in R for x in r['minutes']]
    out[name] = dict(decisions=sum(r['router_items'] for r in R) / 5, reread=sum(r['router_ctx_read'] for r in R) / 5, direct=sum(r['passed_through'] for r in R) / 5, p50=pct(mins, .5), p95=pct(mins, .95))
    log(f'  {name:<22}{out[name]["decisions"]:18.0f}{out[name]["reread"]:20,.0f}{out[name]["p50"]:9.1f}{out[name]["p95"]:9.1f}')
a, b = out['no pass-through'], out['pass-through']
log('')
log(f'without pass-through: {a["decisions"] / b["decisions"] - 1:.0%} more decisions, {a["reread"] / b["reread"] - 1:.0%} more history read again')
log(f'with pass-through, {b["direct"]:.0f} messages per morning skip the Router')
log('one unit of history = one message, or one answer of the Router')
save('sa_part3_load', out)
