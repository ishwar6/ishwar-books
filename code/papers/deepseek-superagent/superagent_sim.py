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

This file is the shared model. The scripts sa_part2_morning.py, sa_part3_load.py, sa_part7_tail.py and sa_part8_queue.py run it.
"""
import heapq
import random
from collections import deque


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
    done, calls, read_turns, interrupted, reading = {}, 0, 0, 0, False
    while i < len(msgs) or inbox or tasks:
        while i < len(msgs) and msgs[i]['t'] <= now:
            inbox.append(msgs[i]); i += 1
        if inbox:                                         # new messages stop the work
            batch, inbox = inbox[:CAP], inbox[CAP:]
            if tasks and tasks[0]['left'] < tasks[0]['work'] and not reading:
                interrupted += 1                          # a task was half done; several reads in a row count once
            reading = True
            now += call_time(len(batch)); calls += 1; read_turns += 1
            tasks += [dict(thread=m['thread'], t=m['t'], work=m['work'], left=m['work']) for m in batch if m['kind'] == 'request']
            continue
        if tasks:
            task = tasks[0]
            step = min(CHUNK, task['left'])
            now += call_time(1) + step; task['left'] -= step; calls += 1    # one call starts the blocking run()
            reading = False
            if task['left'] <= 1e-9:
                now += call_time(1); calls += 1               # write the result message
                done[task['thread']] = (now - task['t']) / 60
                tasks.popleft()
            continue
        now = msgs[i]['t']                                # idle until the next message
    return dict(minutes=[done[k] for k in sorted(done)], calls=calls, read_turns=read_turns, interrupted=interrupted,
                end=now / 60)


# ---------------------------------------------------------------- designs 2 and 3: a Router and Workers
def run_two_level(msgs, pass_through, max_workers=None):
    """Event simulation: one Router session and one Worker session per task, all running at the same time.
    max_workers: at most this many tasks are in work at once (None: no limit). A Worker that waits for a place still keeps its messages.
    A Worker that has reported gives its place back. Reading a late follow-up after that needs no place."""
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
    working, waiting = set(), deque()                     # with a limit: the Workers that hold a place, and the line behind them

    def router_wake(now):
        if router['busy'] or not rq:
            return
        b = min(len(rq), CAP)
        batch = [rq.popleft() for _ in range(b)]
        router['busy'] = True; router['calls'] += 1; router['items'] += b; router['batches'].append(b)
        router['ctx_read'] += router['ctx']               # the call reads the Router's whole old context again (the new items are not counted)
        router['ctx'] += b + 1                            # the new items and its own short answer stay in context
        at(now + call_time(b), 'router_done', batch)

    def worker_wake(th, now):
        w = workers[th]
        if w['busy']:
            return
        if max_workers and th not in working and not w['reported']:
            if len(working) >= max_workers:
                if th not in waiting:
                    waiting.append(th)
                return
            working.add(th)
        if w['inbox']:
            b = min(len(w['inbox']), CAP)
            del w['inbox'][:b]
            w['busy'] = True; worker_calls[0] += 1
            at(now + call_time(b), 'worker_done', (th, 0.0))
        elif w['left'] > 1e-9:
            step = min(CHUNK, w['left'])
            w['busy'] = True; worker_calls[0] += 1
            at(now + call_time(1) + step, 'worker_done', (th, step))     # one call starts the work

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
                working.discard(th)
                if waiting:
                    worker_wake(waiting.popleft(), now)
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
