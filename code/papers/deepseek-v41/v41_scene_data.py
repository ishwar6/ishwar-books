"""Writes src/three/papers/v41runs.ts: snapshots of our own simulations (Parts 10, 11 and 13) for the 3D scenes, so that a scene shows the same run as the page."""
import base64, glob, heapq, json, os
import numpy as np
import v41_part10_load as p10, v41_part11_place as p11, v41_part13_wait as p13

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src', 'three', 'papers', 'v41runs.ts')
TICKS, FRAMES = 1000, 32


def pictures():
    files = (sorted(glob.glob(os.path.join(p10.IMG, 'papers', 'deepseek-v4', '*.png')) + glob.glob(os.path.join(p10.IMG, 'deepseek', '**', '*.png'), recursive=True)))[:400]
    return [round(os.path.getsize(f) / 1000) for f in files]


def places(rule):
    """which of the 256 places are in use at each moment: an answer takes the first free place"""
    log = p13.run(rule)['answers']; free = list(range(p13.SLOTS)); heapq.heapify(free); ends, seat, use = [], {}, []
    for i, (a, b) in enumerate(log):
        while ends and ends[0][0] <= a: e, j = heapq.heappop(ends); heapq.heappush(free, seat[j])
        seat[i] = heapq.heappop(free) if free else None
        if seat[i] is not None: heapq.heappush(ends, (b, i)); use.append((a, b, seat[i]))
    out = []
    for t in range(FRAMES):
        m = np.zeros(p13.SLOTS, bool)
        for a, b, s in use:
            if a <= t * TICKS < b: m[s] = True
        out.append(base64.b64encode(np.packbits(m).tobytes()).decode())
    return out


if __name__ == '__main__':
    field = {n: p11.run(d, c)['shots'] for n, d, c in (('fresh', 1, False), ('old', 20, False), ('refuse', 20, True))}
    with open(OUT, 'w') as f:
        f.write('/** Made by code/papers/deepseek-v41/v41_scene_data.py: snapshots of the simulations on the pages. Do not edit by hand. */\n')
        f.write('/** Part 10: the sizes of 328 pictures, in thousand bytes. */\nexport const PICTURES: number[] = ' + json.dumps(pictures(), separators=(',', ':')) + '\n')
        f.write('/** Part 11: sandboxes on each of 200 machines, at four moments. */\nexport const FIELD: Record<string, number[][]> = ' + json.dumps(field, separators=(',', ':')) + '\n')
        f.write(f'/** Part 13: which of 256 places are in use, each {TICKS:,} ticks. One bit for each place. */\nexport const PLACES: Record<string, string[]> = ' + json.dumps({r: places(n) for r, n in (('all', 'wait for all'), ('batch', 'full batch'), ('group', 'whole group'), ('any', 'any 8 answers'))}, separators=(',', ':')) + '\n')
    print(os.path.getsize(OUT), 'bytes')
