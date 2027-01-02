"""The 3D scene of Part 6: the batch and the queue of the simulated engine over four minutes, at three loads.

The same engine, seed and traffic as the load sweep of queueing.py (section 3). This only saves what that sweep saw:
  requests  one entry for each request that arrives in the first 240 s, in tenths of a second:
            gap since the previous arrival, wait until it joins the batch, time in the batch; then its output tokens
  rows      every 2 seconds: in the batch, in the queue, median TTFT of the requests that arrived in the last
            10 seconds (ms), mean step time of the last 4 seconds (ms), which is the gap between two words
Run: python code/serving/scene.py  -> results/scene.json and src/three/infer/loadTrace.ts
(or loadTrace.ts in the folder named by the variable SCENE_OUT)
"""
import json, os
from pathlib import Path
from bisect import bisect_right
from engine import Engine, poisson_workload, run, pct
from common import laptop_cost, RES, HERE

END, EVERY = 240, 2


class Watched(Engine):
    joined = None
    def step(self):
        t, before = self.now, {r.rid for r in self.running}
        dt = super().step()
        for r in self.running + self.finished[-64:]:
            if r.rid not in before and r.rid not in self.joined:
                self.joined[r.rid] = t
        return dt


out = {}
for rate in (4, 8, 10):
    reqs = poisson_workload(rate, 4000, seed=3)
    e = Watched(laptop_cost(), budget=2048, max_seqs=256)
    e.joined = {}
    run(reqs, [e])
    ts = [t for t, *_ in e.trace]
    rows, last, entries = [], 0, []
    for r in reqs:
        if r.arrival > END * 1000: break
        a, j, f = round(r.arrival / 100), round(e.joined[r.rid] / 100), round(r.finish / 100)
        entries.append([a - last, max(0, j - a), max(1, f - max(a, j)), r.output]); last = a
    for s in range(0, END + 1, EVERY):
        i = bisect_right(ts, s * 1000) - 1
        near = [r.first_token - r.arrival for r in reqs if (s - 10) * 1000 <= r.arrival <= s * 1000]
        a = max(0, bisect_right(ts, (s - 4) * 1000) - 1)
        rows.append([e.trace[i][2] if i >= 0 else 0, e.trace[i][1] if i >= 0 else 0,
                     round(pct(near, 50)) if near else 0, round((ts[i] - ts[a]) / max(1, i - a), 1) if i > 0 else 0])
    out[rate] = {'rows': rows, 'requests': entries}
    full = next((r.arrival for r in reqs if e.joined[r.rid] - r.arrival > 1000), None)
    print(f'{rate} per second: batch, queue, wait, gap at 0, 60, 120, 180, 240 s:', rows[::30],
          'most in the batch', max(r[0] for r in rows), 'longest queue', max(r[1] for r in rows),
          'first wait over 1 s:', full and round(full / 1000))
(RES / 'scene.json').write_text(json.dumps(out) + '\n')
pack = lambda es: ';'.join(','.join(map(str, x)) for x in es)
(Path(os.environ.get('SCENE_OUT', HERE.parents[1] / 'src/three/infer')) / 'loadTrace.ts').write_text(
    '// Written by code/serving/scene.py: what the simulated engine of Part 6 did in its first four minutes.\n'
    '/** Every 2 seconds: in the batch, in the queue, wait for the first word (ms), gap between two words (ms). */\n'
    'export const ROWS: Record<number, number[][]> = ' + json.dumps({k: v['rows'] for k, v in out.items()}).replace('"', '').replace(' ', '') + '\n'
    '/** Each request: tenths of a second since the last arrival, in the queue, in the batch; tokens written. */\n'
    'export const REQUESTS: Record<number, string> = ' + json.dumps({k: pack(v['requests']) for k, v in out.items()}).replace(' ', '') + '\n')
