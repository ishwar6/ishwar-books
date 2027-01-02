"""Unit tests for the engine simulator. Run: python3 -m unittest discover -s code/serving -p 'test_*.py'"""
import unittest
from engine import Engine, StallEngine, LinearCost, Request, poisson_workload, run, summarize, pct

COST = LinearCost(10.0, 0.04, 4e-6, 3e-4)


class EngineTest(unittest.TestCase):
    def test_every_request_finishes_with_its_tokens(self):
        reqs = poisson_workload(6, 400, seed=1)
        e = Engine(COST, budget=512, max_seqs=64)
        run(reqs, [e])
        for r in reqs:
            self.assertIsNotNone(r.finish)
            self.assertEqual(r.generated, r.output)
            self.assertEqual(len(r.token_times), r.output)
            self.assertLessEqual(r.arrival, r.first_token)
            self.assertEqual(r.token_times, sorted(r.token_times))

    def test_single_request_timing(self):
        r = Request(0, 0.0, 100, 3)
        e = Engine(COST, budget=4096)
        run([r], [e])
        prefill = COST(100, 100 * 101 // 2, 100)
        self.assertAlmostEqual(r.first_token, prefill)
        self.assertAlmostEqual(r.finish, prefill + COST(1, 0, 101) + COST(1, 0, 102))

    def test_decode_reads_the_positions_that_measure_py_counts(self):
        """measure.py fits a decode with c cached tokens as b * (c + 1) positions, and a prefill of n as n."""
        seen = []
        def cost(new, pairs, kv_read=0, dec_pairs=0):
            seen.append((new, kv_read, dec_pairs)); return 10.0
        run([Request(i, 0.0, 512, 3) for i in range(2)], [Engine(cost, budget=4096)])
        self.assertEqual(seen, [(1024, 1024, 0), (2, 2 * 513, 2 * 513), (2, 2 * 514, 2 * 514)])

    def test_router_does_not_see_the_end_of_a_running_step(self):
        cost = lambda *a: 10.0
        r = Request(0, 0.0, 100, 2)                    # prefill 0-10 ms, last token at 20 ms
        e = Engine(cost); e.add(r)
        e.advance_to(15.0)
        self.assertEqual((e.now, e.outstanding(), e.busy_until(15.0)), (20.0, 1, 15.0))
        e.advance_to(20.0)
        self.assertEqual((e.outstanding(), e.busy_until(20.0)), (0, 20.0))

    def test_arrivals_during_a_freeze_join_the_first_step_after_it(self):
        reqs = [Request(0, 0.0, 100, 50), Request(1, 200.0, 100, 2)]
        e = StallEngine(lambda *a: 10.0, at=100, stall=1000)
        run(reqs, [e])
        self.assertEqual(reqs[1].first_token, 1110.0)  # frozen from 100 to 1,100 ms, then one step

    def test_chunked_prefill_splits_long_prompt(self):
        r = Request(0, 0.0, 1000, 2)
        e = Engine(COST, budget=256)
        run([r], [e])
        self.assertEqual(e.steps, 4 + 1)      # ceil(1000 / 256) prefill steps, then one decode step

    def test_prefix_cache_hit_skips_prefill(self):
        a = Request(0, 0.0, 600, 2, prefix=7, prefix_len=500)
        b = Request(1, 10_000.0, 600, 2, prefix=7, prefix_len=500)
        e = Engine(COST, budget=4096, cache_capacity=1000)
        run([a, b], [e])
        self.assertEqual(a.cached, 0)
        self.assertEqual(b.cached, 500)
        self.assertLess(b.first_token - b.arrival, a.first_token - a.arrival)

    def test_preemption_under_tiny_memory_still_finishes(self):
        reqs = poisson_workload(20, 200, seed=2, output=(200, 0.5, 50, 400))
        e = Engine(COST, budget=512, max_seqs=64, kv_capacity=6000)
        run(reqs, [e])
        self.assertGreater(e.preemptions, 0)
        self.assertTrue(all(r.finish is not None and r.generated == r.output for r in reqs))

    def test_clock_never_moves_backwards_when_all_are_cancelled_in_a_freeze(self):
        reqs = [Request(i, 100.0 * i, 200, 20, deadline=100.0 * i + 5000) for i in range(400)]
        seen = []
        class Watched(StallEngine):
            def __setattr__(self, name, value):       # every value the clock ever takes
                if name == 'now': seen.append(value)
                super().__setattr__(name, value)
        e = Watched(COST, budget=2048, at=1000, stall=20_000, cancel_on_timeout=True)
        run(reqs, [e])
        self.assertTrue(e.done_stall and any(r.cancelled for r in reqs))
        back = [(a, b) for a, b in zip(seen, seen[1:]) if b < a]
        self.assertEqual(back, [], 'the clock moved backwards')
        self.assertFalse(any(1100 < t < 21_000 for r in reqs for t in r.token_times), 'work was done during the freeze')

    def _tight(self, check):
        """A busy engine with little memory; check(engine) runs after every step."""
        class Watched(Engine):
            def step(self):
                dt = super().step(); check(self)
                return dt
        reqs = poisson_workload(20, 300, seed=2, output=(200, 0.5, 50, 400))
        e = Watched(COST, budget=512, max_seqs=64, kv_capacity=6000)
        run(reqs, [e])
        self.assertGreater(e.preemptions, 0)
        return reqs, e

    def test_kv_use_never_passes_the_limit(self):
        used = []
        self._tight(lambda e: used.append(e.kv_used()))
        self.assertLessEqual(max(used), 6000)

    def test_no_token_is_counted_twice_after_an_eviction(self):
        over = []
        reqs, e = self._tight(lambda e: over.extend(r.rid for r in e.running if r.kv() > r.prompt + r.generated))
        self.assertEqual(over, [])
        self.assertTrue(all(r.finish is not None and r.generated == r.output for r in reqs))

    def test_half_read_prompts_cannot_block_each_other(self):
        reqs = [Request(i, float(i), 900, 20) for i in range(4)]
        e = Engine(COST, budget=300, kv_capacity=1000)
        run(reqs, [e])
        self.assertTrue(all(r.finish is not None for r in reqs))

    def test_full_queue_refuses_and_impossible_request_is_rejected(self):
        e = Engine(COST, max_seqs=1, max_waiting=2)
        reqs = [Request(i, 0.0, 100, 5) for i in range(5)]
        run(reqs, [e])
        self.assertEqual([r.refused for r in reqs], [False, False, True, True, True])
        self.assertEqual(sum(r.finish is not None for r in reqs), 2)
        with self.assertRaises(ValueError):
            Engine(COST, kv_capacity=100).add(Request(0, 0.0, 90, 20))

    def test_percentile(self):
        self.assertEqual(pct([1, 2, 3, 4, 5], 50), 3)
        self.assertAlmostEqual(pct(list(range(101)), 99), 99)


if __name__ == '__main__':
    unittest.main()
