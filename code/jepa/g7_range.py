"""How far must a planner look? A perfect simulator, a perfect search, and only one thing that changes: the score.

    python g7_range.py       a few seconds -> results/g7_range.json, results/g7_range_stdout.txt

A floor of 15 x 15 squares with a wall in the middle and one door at the top of it. The planner sees every place that it can
reach in H moves (so the search is perfect and the model is the world itself), goes one step towards the best of them, and looks again.
  score 1   straight distance from the imagined place to the goal (through the wall)
  score 2   walking distance (through the door)
"""
import collections
import torch
from common import Log, save
N, DOOR = 15, 2
free = [(x, y) for y in range(N) for x in range(N) if x != N // 2 or y == DOOR]
index = {p: i for i, p in enumerate(free)}
near = [[index[q] for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if q in index] for x, y in free]


def steps_from(a):
    far, todo = {a: 0}, collections.deque([a])
    while todo:
        p = todo.popleft()
        for q in near[p]:
            if q not in far: far[q] = far[p] + 1; todo.append(q)
    return [far[i] for i in range(len(free))]


walk = torch.tensor([steps_from(i) for i in range(len(free))]).float()
spot = torch.tensor(free).float()
line = torch.cdist(spot, spot)


def travel(H, score, budget=60):
    """All trips at once. at[a, g] is where the agent is that started in a and wants to go to g."""
    n = len(free); inside = walk <= H                                     # the places that the planner can imagine from each place
    cost = score[None] + 1e-3 * walk[:, :, None]                          # [now, imagined place, goal]; ties go to the nearer place
    aim = cost.masked_fill(~inside[:, :, None], 1e9).argmin(1)            # [now, goal] -> the best place it can imagine
    go = torch.zeros(n, n, dtype=torch.long)
    for p in range(n):
        for q in near[p]: go[p] = torch.where(walk[q][aim[p]] == walk[p][aim[p]] - 1, q, go[p])
        go[p] = torch.where(aim[p] == p, p, go[p])
    at, goal, path = torch.arange(n)[:, None].repeat(1, n), torch.arange(n), [torch.arange(n)[:, None].repeat(1, n)]
    for _ in range(budget): at = go[at, goal]; path.append(at)
    return at == goal, torch.stack(path)


if __name__ == '__main__':
    say = Log('g7_range'); out = dict(size=N, door=DOOR, squares=len(free), rows=[])
    side = spot[:, 0] < N // 2; room = spot[:, 0] != N // 2
    both = room[:, None] & room[None] & ~torch.eye(len(free), dtype=bool)
    same, other = both & (side[:, None] == side[None]), both & (side[:, None] != side[None])
    say(f'{len(free)} squares; {int(same.sum()):,} trips inside one room, {int(other.sum()):,} trips through the door. Perfect model, perfect search.\n')
    say(f'{"looks ahead":>12s}{"straight distance":>28s}{"walking distance":>24s}'); say(f'{"":12s}{"same room":>16s}{"other room":>12s}{"other room":>24s}')
    for H in (1, 2, 3, 5, 8, 10, 12, 15, 20, 25):
        ok, _ = travel(H, line); ok2, _ = travel(H, walk)
        r = [100 * ok[same].float().mean().item(), 100 * ok[other].float().mean().item(), 100 * ok2[other].float().mean().item()]
        out['rows'].append(dict(H=H, same=r[0], other=r[1], walk=r[2])); say(f'{H:12d}{r[0]:16.1f}{r[1]:12.1f}{r[2]:24.1f}')
    a, b = index[(3, 12)], index[(11, 12)]
    out['trip'] = dict(start=free[a], goal=free[b], line=line[a, b].item(), walk=walk[a, b].item(), need=next(H for H in range(1, 60) if travel(H, line)[0][a, b]))
    say(f'\nOne trip: {free[a]} to {free[b]}: {line[a, b].item():.0f} squares through the wall, {walk[a, b].item():.0f} steps through the door.')
    say(f'With straight distance it arrives only if the planner looks at least {out["trip"]["need"]} steps ahead.')
    save('g7_range', out)
