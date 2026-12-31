"""Our simulation, not the paper's experiment.

A small, deterministic picture of two ideas from DeepSeek Harness's essay "Exploring Super-agent Design"
(official English, X Article, Nov 2026):

  Part A (the idea of the essay's §7.1). One busy morning of a dev team's group chat and GitHub: 300 messages,
          20 of them work requests. Three designs handle the same stream:
            1. single session: one ReAct loop reads every message and does every task itself;
            2. Router + Workers, without pass-through: the Router reads every message, and forwards follow-ups;
            3. Router + Workers, with pass-through: follow-ups on a Thread that has a Worker go straight to it.
  Part B (the idea of §7.2). One Router alone, fed Triggers at a steady random rate from 1 to 40 per minute,
          with and without batching (merging the queued Triggers into one model call).

No model is called. A "model call" is a timer, and coding work is a timer too, as in the essay's own experiment.
All the constants below are our assumptions; the only two numbers taken from the essay are the call times at
batch 1.0 and 2.8 (§7.2), which fix our straight-line call-time model. Same seeds, same output, every run.

    python superagent_sim.py      # about a second; writes results/superagent_sim.json and _stdout.txt
"""
import heapq
import json
import os
import random
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
os.makedirs(RESULTS, exist_ok=True)
LINES = []


def log(*args):
    line = ' '.join(str(a) for a in args)
    print(line)
    LINES.append(line)


# ---------------------------------------------------------------- assumptions (ours), one place
T_AT_1, T_AT_2_8 = 2.5, 3.9                    # essay §7.2: time per request at batch 1.0 and 2.8 (seconds)
PER_EXTRA = (T_AT_2_8 - T_AT_1) / (2.8 - 1.0)  # our straight line through those two points: 0.78 s per extra Trigger
CAP = 20                                       # most Triggers in one call (the open prototype's route tool takes 1 to 20)
CHUNK = 60.0                                   # a blocking run() of the work timer lasts at most 60 s
MORNING = 3600.0                               # one hour of messages
N_MESSAGES, N_REQUESTS = 300, 20               # the same scale as the essay's runs (about 300 and about 20)
WORK_MIN, WORK_MAX = 120.0, 240.0              # each task needs 2 to 4 minutes of (simulated) work
SEEDS = [0, 1, 2, 3, 4]                        # five runs per design, as in the essay


def call_time(b):
    """Seconds for one model call that reads b merged Triggers: long input, short output."""
    return T_AT_1 + PER_EXTRA * (b - 1)


# ---------------------------------------------------------------- the busy morning
def morning(seed):
    """300 messages: 20 work requests, each opening a Thread with 2-4 follow-ups and 1-3 CI messages; the rest chatter."""
    rng = random.Random(seed)
    msgs = []
    for k in range(N_REQUESTS):
        t0 = rng.uniform(60, 2700)
        th = f'T{k + 1:02d}'
        msgs.append(dict(t=t0, kind='request', thread=th, work=rng.uniform(WORK_MIN, WORK_MAX)))
        msgs += [dict(t=t0 + rng.uniform(20, 300), kind='followup', thread=th) for _ in range(rng.randint(2, 4))]
        msgs += [dict(t=t0 + rng.uniform(60, 300), kind='ci', thread=th) for _ in range(rng.randint(1, 3))]
    msgs += [dict(t=rng.uniform(0, MORNING), kind='chatter', thread=None) for _ in range(N_MESSAGES - len(msgs))]
    msgs.sort(key=lambda m: m['t'])
    for i, m in enumerate(msgs):
        m['id'] = i
    return msgs


def pct(xs, p):
    """Percentile with linear interpolation (numpy's default)."""
    s = sorted(xs)
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ---------------------------------------------------------------- design 1: one session does everything
def run_single(msgs):
    """One ReAct loop. Between blocking work chunks it reads everything that arrived (merged into one call)."""
    i, now, inbox, tasks = 0, 0.0, [], deque()
    done, calls, read_turns, interrupted = {}, 0, 0, 0
    while i < len(msgs) or inbox or tasks:
        while i < len(msgs) and msgs[i]['t'] <= now:
            inbox.append(msgs[i]); i += 1
        if inbox:                                         # new messages stop the work
            batch, inbox = inbox[:CAP], inbox[CAP:]
            if tasks and tasks[0]['left'] < tasks[0]['work']:
                interrupted += 1                          # a task was half done
            now += call_time(len(batch)); calls += 1; read_turns += 1
            tasks += [dict(thread=m['thread'], t=m['t'], work=m['work'], left=m['work']) for m in batch if m['kind'] == 'request']
            continue
        if tasks:
            task = tasks[0]
            step = min(CHUNK, task['left'])
            now += step; task['left'] -= step; calls += 1    # one call starts the blocking run()
            if task['left'] <= 1e-9:
                now += call_time(1); calls += 1               # write the result message
                done[task['thread']] = (now - task['t']) / 60
                tasks.popleft()
            continue
        now = msgs[i]['t']                                # idle until the next message
    return dict(minutes=[done[k] for k in sorted(done)], calls=calls, read_turns=read_turns, interrupted=interrupted,
                end=now / 60)


# ---------------------------------------------------------------- designs 2 and 3: a Router and Workers
def run_two_level(msgs, pass_through):
    """Event simulation: one Router session and one Worker session per task, all running at the same time."""
    ev, seq = [], [0]

    def at(t, kind, data=None):
        seq[0] += 1
        heapq.heappush(ev, (t, seq[0], kind, data))

    for m in msgs:
        at(m['t'], 'arrive', m)
    rq = deque()                                          # the Router's queue of Triggers and Worker reports
    router = dict(busy=False, calls=0, items=0, ctx=0, ctx_read=0, batches=[])
    workers, done, req_t = {}, {}, {}
    worker_calls = [0]
    direct = [0]

    def router_wake(now):
        if router['busy'] or not rq:
            return
        b = min(len(rq), CAP)
        batch = [rq.popleft() for _ in range(b)]
        router['busy'] = True; router['calls'] += 1; router['items'] += b; router['batches'].append(b)
        router['ctx_read'] += router['ctx'] + b           # the call re-reads the Router's whole context, plus the new items
        router['ctx'] += b + 1                            # the new items and its own short answer stay in context
        at(now + call_time(b), 'router_done', batch)

    def worker_wake(th, now):
        w = workers[th]
        if w['busy']:
            return
        if w['inbox']:
            b = min(len(w['inbox']), CAP)
            del w['inbox'][:b]
            w['busy'] = True; worker_calls[0] += 1
            at(now + call_time(b), 'worker_done', (th, 0.0))
        elif w['left'] > 1e-9:
            step = min(CHUNK, w['left'])
            w['busy'] = True; worker_calls[0] += 1
            at(now + step, 'worker_done', (th, step))

    while ev:
        now, _, kind, data = heapq.heappop(ev)
        if kind == 'arrive':
            m = data
            if pass_through and m['thread'] in workers:     # Fast Path: code hands it to the subscribed Worker
                workers[m['thread']]['inbox'].append(m); direct[0] += 1
                worker_wake(m['thread'], now)
            else:                                           # Slow Path: the Router sees it
                rq.append(m)
                router_wake(now)
        elif kind == 'router_done':
            router['busy'] = False
            for m in sorted(data, key=lambda m: m['kind'] != 'request'):   # create Workers before forwarding to them
                if m['kind'] == 'request':
                    req_t[m['thread']] = m['t']
                    workers[m['thread']] = dict(busy=False, inbox=[], left=m['work'], reported=False)
                    worker_wake(m['thread'], now)
                elif m['kind'] in ('followup', 'ci') and m['thread'] in workers:
                    workers[m['thread']]['inbox'].append(m)        # forwarded by the Router
                    worker_wake(m['thread'], now)
                elif m['kind'] == 'report':
                    done[m['thread']] = (now - req_t[m['thread']]) / 60   # the Router posts the result
            router_wake(now)
        elif kind == 'worker_done':
            th, step = data
            w = workers[th]
            w['busy'] = False
            w['left'] -= step
            if w['left'] <= 1e-9 and not w['reported']:
                w['reported'] = True
                rq.append(dict(kind='report', thread=th, t=now))
                router_wake(now)
            worker_wake(th, now)
    b = router['batches']
    return dict(minutes=[done[k] for k in sorted(done)], router_calls=router['calls'], router_items=router['items'],
                router_ctx_read=router['ctx_read'], mean_batch=sum(b) / len(b), max_batch=max(b),
                worker_calls=worker_calls[0], calls=router['calls'] + worker_calls[0], passed_through=direct[0])


# ---------------------------------------------------------------- Part B: one Router alone, batching on and off
def router_alone(rate_per_min, batching, seed, minutes=20.0):
    rng = random.Random(1000 + seed)
    arrivals, t = [], 0.0
    while True:
        t += rng.expovariate(rate_per_min / 60.0)
        if t > minutes * 60:
            break
        arrivals.append(t)
    i, now, q = 0, 0.0, deque()
    sizes, times, waits, busy = [], [], [], 0.0
    while i < len(arrivals) or q:
        while i < len(arrivals) and arrivals[i] <= now:
            q.append(arrivals[i]); i += 1
        if not q:
            now = arrivals[i]
            continue
        b = min(len(q), CAP) if batching else 1
        batch = [q.popleft() for _ in range(b)]
        dt = call_time(b)
        now += dt; busy += dt
        sizes.append(b); times.append(dt)
        waits += [now - a for a in batch]
    return dict(n=len(arrivals), calls=len(sizes), sizes=sizes, times=times, waits=waits, busy=busy)


def sweep(rates, batching):
    rows = []
    for r in rates:
        runs = [router_alone(r, batching, s) for s in SEEDS]
        sizes = [x for run in runs for x in run['sizes']]
        times = [x for run in runs for x in run['times']]
        waits = [x for run in runs for x in run['waits']]
        n = sum(run['n'] for run in runs)
        rows.append(dict(rate=r, triggers=n, calls=len(sizes), mean_batch=sum(sizes) / len(sizes),
                         time_per_request=sum(times) / len(times),
                         time_per_decision=sum(run['busy'] for run in runs) / n,
                         mean_wait=sum(waits) / len(waits), p95_wait=pct(waits, 0.95)))
    return rows


# ---------------------------------------------------------------- run
def main():
    log('Our simulation, not the paper\'s experiment. No model is called: model calls and coding work are timers.')
    log(f'call time for b merged Triggers = {T_AT_1} + {PER_EXTRA:.3f} x (b - 1) s  (a line through the essay\'s two §7.2 points)')
    log(f'work per task {WORK_MIN / 60:.0f}-{WORK_MAX / 60:.0f} min, blocking run() chunks of {CHUNK:.0f} s, '
        f'at most {CAP} Triggers per call, {len(SEEDS)} runs per design')
    m0 = morning(0)
    kinds = {k: sum(m['kind'] == k for m in m0) for k in ('request', 'followup', 'ci', 'chatter')}
    log('')
    log('== A. One busy morning: 300 messages to one agent')
    log(f'run 0: {len(m0)} messages in {MORNING / 60:.0f} min: ' + ', '.join(f'{v} {k}' for k, v in kinds.items()))
    first = next(i for i, m in enumerate(m0) if m['kind'] == 'request')
    shown = [m for m in m0[first:] if m['kind'] != 'chatter'][:8]
    skipped = sum(m['kind'] == 'chatter' for m in m0 if shown[0]['t'] <= m['t'] <= shown[-1]['t'])
    log('the first eight work-related messages of run 0, and who reads each one in the three designs:')
    log(f'  {"time":>6}  {"kind":<9}{"thread":<8}{"single":<10}{"no pass-through":<19}{"pass-through"}')
    for m in shown:
        on_thread = m['kind'] in ('followup', 'ci')
        log(f'  {m["t"] / 60:5.1f}m  {m["kind"]:<9}{m["thread"] or "-":<8}{"session":<10}'
            f'{"Router -> Worker" if on_thread else "Router":<19}{"Worker directly" if on_thread else "Router"}')
    log(f'  ({skipped} chatter messages arrived in the same minutes; every design reads them too, in the session or the Router)')

    designs = {
        'single session': [run_single(morning(s)) for s in SEEDS],
        'Router + Workers, no pass-through': [run_two_level(morning(s), False) for s in SEEDS],
        'Router + Workers, pass-through': [run_two_level(morning(s), True) for s in SEEDS],
    }
    log('')
    log('== B. Task completion time (request to result message), 100 tasks = 20 tasks x 5 runs')
    log(f'  {"design":<36}{"p50 min":>8}{"p95 min":>9}{"max min":>9}{"model calls/run":>17}')
    summary = {}
    for name, runs in designs.items():
        mins = [x for r in runs for x in r['minutes']]
        calls = sum(r['calls'] for r in runs) / len(runs)
        summary[name] = dict(p50=pct(mins, 0.5), p95=pct(mins, 0.95), max=max(mins), mean=sum(mins) / len(mins),
                             tasks=len(mins), calls_per_run=calls)
        log(f'  {name:<36}{pct(mins, 0.5):8.1f}{pct(mins, 0.95):9.1f}{max(mins):9.1f}{calls:17.0f}')
    single = designs['single session']
    summary['single session']['interrupted_per_run'] = sum(r['interrupted'] for r in single) / len(single)
    summary['single session']['read_turns_per_run'] = sum(r['read_turns'] for r in single) / len(single)
    summary['single session']['last_result_min'] = sum(r['end'] for r in single) / len(single)
    log(f'  single session: a half-done task was stopped for new messages {summary["single session"]["interrupted_per_run"]:.0f} '
        f'times per run;')
    log(f'  its last result came at minute {summary["single session"]["last_result_min"]:.0f} on average (the last request arrives before minute 45)')

    log('')
    log('== C. What pass-through changes: the Router\'s load per run (mean of 5 runs)')
    log(f'  {"design":<36}{"Router decisions":>18}{"Router calls":>14}{"mean batch":>12}{"context re-read":>17}')
    for name in ('Router + Workers, no pass-through', 'Router + Workers, pass-through'):
        runs = designs[name]
        d = {k: sum(r[k] for r in runs) / len(runs) for k in ('router_items', 'router_calls', 'router_ctx_read', 'passed_through')}
        d['mean_batch'] = sum(r['router_items'] for r in runs) / sum(r['router_calls'] for r in runs)
        summary[name].update(router_decisions=d['router_items'], router_calls=d['router_calls'],
                             router_ctx_read=d['router_ctx_read'], mean_batch=d['mean_batch'], passed_through=d['passed_through'])
        log(f'  {name:<36}{d["router_items"]:18.0f}{d["router_calls"]:14.0f}{d["mean_batch"]:12.2f}{d["router_ctx_read"]:17,.0f}')
    a, b = summary['Router + Workers, no pass-through'], summary['Router + Workers, pass-through']
    more_dec = a['router_decisions'] / b['router_decisions'] - 1
    more_ctx = a['router_ctx_read'] / b['router_ctx_read'] - 1
    log(f'  without pass-through the Router makes {more_dec:.0%} more decisions and re-reads {more_ctx:.0%} more context;')
    log(f'  p50 changes by {a["p50"] - b["p50"]:+.1f} min. With pass-through, {b["passed_through"]:.0f} messages per run skip the Router.')
    log('  (the essay, §7.1: about 30% more decisions and 37% more cache-read tokens, same completion time)')

    rates = [1, 5, 10, 20, 30, 40]
    on, off = sweep(rates, True), sweep(rates, False)
    log('')
    log('== D. One Router alone: Triggers per minute vs batching (20 min per rate, 5 runs)')
    log(f'  {"rate/min":>8}{"mean batch":>11}{"s/request":>10}{"s/decision":>11}{"mean wait s":>12}   {"no batching: wait s":>20}')
    for r_on, r_off in zip(on, off):
        log(f'  {r_on["rate"]:8d}{r_on["mean_batch"]:11.2f}{r_on["time_per_request"]:10.2f}{r_on["time_per_decision"]:11.2f}'
            f'{r_on["mean_wait"]:12.1f}   {r_off["mean_wait"]:20.1f}')
    log(f'  one Trigger per call can serve at most {60 / T_AT_1:.0f} per minute; above that the queue only grows')
    est = {}
    for r in rates:
        lam = r / 60.0
        if lam * T_AT_1 >= 1:      # the Router is always busy: the next batch is what arrived during this call
            est[r] = lam * (T_AT_1 - PER_EXTRA) / (1 - lam * PER_EXTRA)
    log('  steady-state rule B = rate x T(B), solved: B = rate x (2.5 - 0.778) / (1 - rate x 0.778), rate in Triggers per second:')
    log('  ' + ', '.join(f'{r}/min: rule {b:.2f}, simulation {next(x for x in on if x["rate"] == r)["mean_batch"]:.2f}' for r, b in est.items()))
    log('  (the essay, §7.2: batch 1.0 -> 2.8, 2.5 -> 3.9 s per request, 6.4 -> 1.6 s per decision, about 1 -> 40 per minute)')

    out = dict(note="Our simulation, not the paper's experiment. Deterministic; no model calls.",
               assumptions=dict(call_time_at_1=T_AT_1, call_time_per_extra_trigger=PER_EXTRA, cap=CAP, chunk_s=CHUNK,
                                morning_s=MORNING, messages=N_MESSAGES, requests=N_REQUESTS,
                                work_s=[WORK_MIN, WORK_MAX], seeds=SEEDS),
               run0_kinds=kinds, designs=summary, batching=dict(rates=rates, batching_on=on, batching_off=off, steady_state_rule=est))
    json.dump(out, open(os.path.join(RESULTS, 'superagent_sim.json'), 'w'), indent=1)
    open(os.path.join(RESULTS, 'superagent_sim_stdout.txt'), 'w').write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
