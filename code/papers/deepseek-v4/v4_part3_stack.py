"""Part 3: why the constraint? We stack 122 mixing steps (2 for each of 61 blocks) of 4 copies. Each raw matrix is the identity plus small
random numbers. Once we use it as it is, once after exp and 20 rounds of column and row scaling. 200 random stacks. We measure the spectral norm of the
product after each step. The median and the largest value are taken anew at each step, over all stacks."""
import numpy as np
from common import Log, save
from v4_part3_real import sinkhorn

log, rng, N, L, noise = Log('v4_part3_stack'), np.random.default_rng(0), 200, 122, 0.1
log(f'{N} random stacks of {L} steps, 4 copies, noise {noise}')
free, tied = np.zeros((N, L)), np.zeros((N, L))
for i in range(N):
    P, Q = np.eye(4), np.eye(4)
    for l in range(L):
        raw = np.eye(4) + noise * rng.standard_normal((4, 4))
        P, Q = raw @ P, sinkhorn(raw) @ Q
        free[i, l], tied[i, l] = np.linalg.norm(P, 2), np.linalg.norm(Q, 2)
log(f'{"steps":>6}{"free: median":>15}{"free: largest":>16}{"constrained: largest":>23}')
marks = [1, 10, 30, 61, 122]
for s in marks:
    log(f'{s:>6}{np.median(free[:, s - 1]):>14.2f}x{free[:, s - 1].max():>15.1f}x{tied[:, s - 1].max():>22.4f}x')
save('v4_part3_stack', {'median': np.median(free, 0).tolist(), 'worst': free.max(0).tolist(), 'tied': tied.max(0).tolist()})
