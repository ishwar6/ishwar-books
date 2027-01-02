"""Part 8: Figure 5 in numbers. The figure is an illustration without a time axis. We measured the bars in the PDF (in points) and checked both printed
speedups, 1.42 and 1.92. Then we take the same lengths and cut the work into more waves, with a simpler plan than that of (c)."""
from common import Log, save

D, L1, ACT, L2, GAP, GAP2 = 68.87, 116.16, 18.54, 58.08, 4.59, 3.87      # orders in, step 1, between, step 2, the gap before step 1, and the gap in (b) between the starts of step 2 and plates out
C = 2 * D                                                    # plates out: 2 bytes for a number, orders 1 byte. The drawn bar agrees
NAIVE = D + L1 + ACT + L2 + C
COMET = GAP + L1 + ACT + GAP2 + C
OURS = GAP + 4.84 + (36.97 + 12.16 + 12.16) + C           # the last row of (c): three activations and three combines, one after the other
COMP, COMM = L1 + ACT + L2, D + C


def waves(k):
    """One link and one cook, work in k equal waves, no gaps. Each free worker takes the next job that is ready; finished plates go first."""
    d, w, c = D / k, COMP / k, C / k
    link = cook = 0.0; came, done, nd, nw, nc = [], [], 0, 0, 0
    while nc < k:
        t_cook = max(cook, came[nw]) if nw < len(came) else None
        t_out = max(link, done[nc]) if nc < len(done) else None
        t_in = link if nd < k else None
        t, job = min((t, j) for t, j in ((t_out, 0), (t_in, 1), (t_cook, 2)) if t is not None)
        if job == 0: link = t + c; nc += 1
        elif job == 1: link = t + d; came.append(link); nd += 1
        else: cook = t + w; done.append(cook); nw += 1
    return max(link, cook)


if __name__ == '__main__':
    log = Log('v4_part8_waves'); p = lambda v: f'{100 * v / NAIVE:.1f}'
    log('the bars of Figure 5, with plan (a) = 100')
    log(f'  orders in {p(D)}, step 1 {p(L1)}, between {p(ACT)}, step 2 {p(L2)}, plates out {p(C)}'); log(f'  all computing {p(COMP)}, all travel {p(COMM)}')
    log(f'plan (b): time {p(COMET)}, speedup {NAIVE / COMET:.2f}'); log(f'plan (c): time {p(OURS)}, speedup {NAIVE / OURS:.2f}')
    log('our simulation with the same times, without gaps:'); res = {'pct': {k: 100 * v / NAIVE for k, v in dict(D=D, L1=L1, ACT=ACT, L2=L2, C=C, GAP=GAP, GAP2=GAP2, COMP=COMP, COMM=COMM, COMET=COMET, OURS=OURS).items()}, 'waves': {}}
    for k in (1, 2, 3, 4, 8, 16, 32, 64, 256):
        res['waves'][k] = NAIVE / waves(k); log(f'{k:>5} waves: time {p(waves(k)):>5}, speedup {NAIVE / waves(k):.2f}')
    res['limit'] = NAIVE / max(COMP, COMM); log(f'the limit, if the longer job never waits: {res["limit"]:.2f}'); save('v4_part8_waves', res)
