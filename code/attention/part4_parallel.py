"""The delta rule and its gated form for a whole text at once, without a loop over the tokens.

The state after t tokens is a sum of outer products, S_t = sum_i decay(i, t) * u_i k_i^T, where u_i is the corrected value
    u_t = beta_t * (v_t - sum_{i<t} decay(i, t) (k_i . k_t) u_i)            (Yang et al. 2024, equation 3, with a gate added)
These are T equations with a triangular matrix, so one triangular solve gives every u at once.
Writes results/part4_parallel.json.   usage: python part4_parallel.py"""
import json, math, time
import torch
import torch.nn.functional as F


def gated_delta_parallel(q, k, v, log_alpha, beta):
    """q, k: (..., T, d_k) with length 1; v: (..., T, d_v); log_alpha, beta: (..., T). Returns o: (..., T, d_v)."""
    T = k.shape[-2]
    c = log_alpha.cumsum(-1)                                             # decay(i, t) = exp(c_t - c_i): everything that fades after i
    decay = torch.exp((c[..., :, None] - c[..., None, :]).clamp(max=0)).tril()
    L = beta[..., :, None] * (k @ k.transpose(-1, -2)) * decay            # how much of fact i the key t already reads
    L = L.tril(-1) + torch.eye(T, device=k.device, dtype=k.dtype)
    u = torch.linalg.solve_triangular(L, beta[..., :, None] * v, upper=False, unitriangular=True)
    return ((q @ k.transpose(-1, -2)) * decay) @ u                       # from here on it is linear attention with values u


def gated_delta_loop(q, k, v, log_alpha, beta):
    S = torch.zeros(*k.shape[:-2], v.shape[-1], k.shape[-1], dtype=k.dtype, device=k.device)
    out = []
    for t in range(k.shape[-2]):
        kt = k[..., t, :]
        S = log_alpha[..., t].exp()[..., None, None] * S
        gap = beta[..., t, None] * (v[..., t, :] - (S @ kt[..., None])[..., 0])
        S = S + gap[..., :, None] * kt[..., None, :]
        out.append((S @ q[..., t, :, None])[..., 0])
    return torch.stack(out, -2)


if __name__ == '__main__':
    OUT = {}
    # 1. the example of the page: three tokens, keys of two numbers, values of one number, no gate, beta = 1
    k = torch.tensor([[1., 0.], [0.6, 0.8], [1., 0.]], dtype=torch.float64)
    v = torch.tensor([[10.], [5.], [7.]], dtype=torch.float64)
    one, zero = torch.ones(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    G = k @ k.T
    u = torch.linalg.solve_triangular(G.tril(-1) + torch.eye(3, dtype=torch.float64), v, upper=False, unitriangular=True)
    S = (u * k).sum(0)
    w = torch.linalg.solve_triangular(G.tril(-1) + torch.eye(3, dtype=torch.float64), k, upper=False, unitriangular=True)
    P = torch.eye(2, dtype=torch.float64) - w.T @ k
    direct = torch.eye(2, dtype=torch.float64)
    for kt in k: direct = direct @ (torch.eye(2, dtype=torch.float64) - torch.outer(kt, kt))
    OUT['example'] = {'u': u[:, 0].tolist(), 'S': S.tolist(), 'read_A': (S @ k[0]).item(), 'read_B': (S @ k[1]).item(),
                      'w': w.tolist(), 'P': P.tolist(), 'P_direct_max_diff': (P - direct).abs().max().item()}
    print('1. three tokens: u =', [round(x, 4) for x in OUT['example']['u']], ' S =', [round(x, 4) for x in OUT['example']['S']],
          ' A reads %.4f, B reads %.4f' % (OUT['example']['read_A'], OUT['example']['read_B']))
    print('   product of the three (I - k k^T), from w: ', [[round(x, 4) for x in r] for r in OUT['example']['P']],
          ' max |diff| to the direct product %.1e' % OUT['example']['P_direct_max_diff'])

    # 2. random inputs: loop and solve agree
    torch.manual_seed(0)
    H, T, d = 4, 256, 32
    q, k = (F.normalize(torch.randn(H, T, d, dtype=torch.float64), dim=-1) for _ in range(2))
    v = torch.randn(H, T, d, dtype=torch.float64)
    la, b = -F.softplus(torch.randn(H, T, dtype=torch.float64) - 3), torch.sigmoid(torch.randn(H, T, dtype=torch.float64))
    diff = (gated_delta_loop(q, k, v, la, b) - gated_delta_parallel(q, k, v, la, b)).abs().max().item()
    OUT['agreement'] = {'heads': H, 'tokens': T, 'd': d, 'max_diff': diff}
    print('2. loop against one triangular solve, %d heads, %d tokens: max |diff| = %.1e' % (H, T, diff))

    # 3. time of a forward and backward pass for a training batch
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    OUT['timing'] = {'device': dev, 'batch': 32, 'heads': 4, 'd': 64, 'ms': {}}
    for T in (64, 128, 256, 512):
        q, k = (F.normalize(torch.randn(32, 4, T, 64, device=dev), dim=-1).requires_grad_() for _ in range(2))
        v = torch.randn(32, 4, T, 64, device=dev, requires_grad=True)
        la, b = -F.softplus(torch.randn(32, 4, T, device=dev) - 3), torch.sigmoid(torch.randn(32, 4, T, device=dev))
        row = {}
        for name, f in (('loop', gated_delta_loop), ('solve', gated_delta_parallel)):
            best = 1e9
            for i in range(4):
                if dev == 'mps': torch.mps.synchronize()
                t0 = time.perf_counter(); f(q, k, v, la, b).square().mean().backward()
                if dev == 'mps': torch.mps.synchronize()
                best = min(best, (time.perf_counter() - t0) * 1000) if i else best
            row[name] = best
        OUT['timing']['ms'][T] = row
        print('3. forward and backward, batch 32, 4 heads, %3d tokens on %s: loop %7.1f ms, one solve %6.1f ms (%.0f times)' % (T, dev, row['loop'], row['solve'], row['loop'] / row['solve']))
    # 4. facts that change: 32 keys in a memory of 64 numbers, each key written 4 times with a new value; read the newest
    gen = torch.Generator().manual_seed(1)
    d, n, times = 64, 32, 4
    res = {}
    for trial in range(50):
        keys = F.normalize(torch.randn(n, d, generator=gen, dtype=torch.float64), dim=-1)
        order = torch.cat([torch.randperm(n, generator=gen) for _ in range(times)])
        vals = torch.randn(len(order), 16, generator=gen, dtype=torch.float64)
        newest = {}
        for i, key in enumerate(order.tolist()): newest[key] = vals[i]
        want = torch.stack([newest[j] for j in range(n)])
        for rule in ('adding', 'delta', 'gated delta'):
            S = torch.zeros(16, d, dtype=torch.float64)
            for i, key in enumerate(order.tolist()):
                kt = keys[key]
                if rule == 'gated delta': S = 0.98 * S
                if rule == 'adding': S = S + torch.outer(vals[i], kt)
                else: S = S + torch.outer(vals[i] - S @ kt, kt)
            got = keys @ S.T
            err = ((got - want).norm(dim=-1) / want.norm(dim=-1)).mean().item()
            res.setdefault(rule, []).append(err)
    OUT['overwrite'] = {'d': d, 'keys': n, 'writes_per_key': times, 'trials': 50, 'gate': 0.98,
                        'mean_relative_error': {r: sum(e) / len(e) for r, e in res.items()}}
    print('4. 32 keys in 64 numbers, each written 4 times; error of the newest value read back:',
          ', '.join('%s %.2f' % (r, e) for r, e in OUT['overwrite']['mean_relative_error'].items()))
    json.dump(OUT, open('results/part4_parallel.json', 'w'), indent=1)
