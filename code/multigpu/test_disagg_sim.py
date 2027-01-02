"""Checks of disagg_sim.py. Each one fails on an earlier version. Run: python code/multigpu/test_disagg_sim.py"""
import disagg_sim as d

MEMORY = 0.9 * 80e9


def test_no_request_arrives_after_the_run():
    for seed in range(5):
        assert max(r['arrive'] for r in d.workload(3, seed, 'chat')) <= d.DUR


def test_decode_gpu_stays_inside_its_memory():
    """Three prefill GPUs can send one decode GPU more caches than it has room for."""
    real, most = d.iter_time, [0]

    def spy(decode_reqs, *a, **k):
        most[0] = max(most[0], sum(r['ctx'] for r in decode_reqs))
        return real(decode_reqs, *a, **k)
    d.iter_time = spy
    try:
        d.simulate(('disagg', 3, 1), 26)
    finally:
        d.iter_time = real
    assert d.W_BYTES + most[0] * d.KV_TOK <= MEMORY, f'{(d.W_BYTES + most[0] * d.KV_TOK) / 1e9:.1f} GB'


def test_a_late_chunk_reads_the_earlier_ones():
    g = d.GPU('chunked')
    g.wait = [dict(id=0, prompt=8000, done=7900, out=2, left=1)]
    end = g.step(0.0, lambda r, t: None)
    assert abs(end - ((d.W_BYTES + 7900 * d.KV_TOK) / d.HBM + d.OVH)) < 1e-9, end


def test_room_is_free_only_after_the_last_token():
    """One prefill and one decode GPU with room for 1,500 tokens, so the second cache must wait for the first answer to end.
    By hand: answer A has 6 tokens, one from prefill and five from decode. Cache B is ready during the fifth of these
    iterations. It may leave only when that iteration ends, and its own first iteration starts after its trip."""
    a, b = (dict(id=i, arrive=0.0, prompt=1000, out=6) for i in (0, 1))
    work, room = d.workload, d.ROOM
    d.workload, d.ROOM = (lambda *x: [a, b]), 1500
    try:
        _, peak = d.simulate(('disagg', 1, 1), 1)
    finally:
        d.workload, d.ROOM = work, room
    prefill = (16e9 * 1000 + 4 * 32 * 4096 * 1000 * 500) / (989e12 * 0.5) + 1e-3
    trip = 1000 * 131072 / 450e9
    step = lambda ctx: (16e9 + ctx * 131072) / (3.35e12 * 0.7) + 1e-3
    end_a = prefill + trip + sum(step(1000 + i) for i in range(5))
    assert end_a - step(1004) < 2 * prefill + trip < end_a           # cache B is ready inside the last iteration of A
    assert abs(a['times'][-1] - end_a) < 1e-9, a['times'][-1]
    assert abs(b['times'][1] - (end_a + trip + step(1000))) < 1e-9, f"{b['times'][1] * 1e3:.3f} ms, by hand {(end_a + trip + step(1000)) * 1e3:.3f}"
    assert peak <= 1500


if __name__ == '__main__':
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            try:
                f(); print('ok    ', name)
            except AssertionError as e:
                bad += 1; print('FAILED', name, e)
    raise SystemExit(bad)
