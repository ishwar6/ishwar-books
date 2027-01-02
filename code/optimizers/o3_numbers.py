"""The numbers of the runs, in the form in which they stand on the pages. test_o3.py looks for each of them."""
from common import load
def numbers():
    L, M, S, C, P = (load('o3_' + k)for k in ('layers', 'memory', 'sign', 'curve', 'sharp')); out = []
    for v in L['runs'].values(): out.append((0, f'{v["mean"]:.1f}%'))
    for v in (L['ratio'][0], L['ratio'][1], L['ratio'][4]): out.append((0, f'{v[2]:.0f}'))
    for k in ('AdamW', 'Adafactor', '8-bit Adam', '8-bit, naive'): out += [(1, f'{M[k]["mean"]:.3f}'), (1, f'{M[k]["bytes"] / M[k]["weights"]:.2f}')]
    for k, v in S.items():
        if isinstance(v, dict): out.append((2, f'{v["mean"]:.3f}'))
    for k in ('AdamW', 'Sophia-G, gamma 0.01', 'Sophia-G, gamma 0.05'): out += [(3, f'{C[k]["mean"]:.3f}')]
    for k in P:
        if isinstance(P[k], dict) and 'rho' in P[k]: out += [(4, f'{P[k][a]["mean"]:.1f}%') for a in ('plain', 'SAM', 'plain best', 'SAM best')]
    return out
if __name__ == '__main__':
    for n in numbers(): print(*n)
