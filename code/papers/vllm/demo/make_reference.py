"""Reference cases for the vLLM demo (/papers/vllm/demo), made with our from-scratch minivllm package.

The demo runs a TypeScript copy of minivllm in the browser (src/demos/vllm/sim.ts). This script runs the Python
originals on fixed cases and saves what they do, so check_browser.mjs can compare the two, number for number.
No model is needed: the scheduler and the block manager only care about how many tokens each sequence has, so a
stub engine replaces the model with "write one token". Everything runs on the CPU in a few seconds.

What it makes (results/reference.json):
  1. eq4: PagedAttention, Eq. 4 (minivllm/attention.py) on random float64 numbers, against PyTorch's
     scaled_dot_product_attention on a contiguous copy; plus the Background example of Part 3.
  2. blocks: block tables, reference counts and copy-on-write (minivllm/block_manager.py) replayed for
     Figure 8 (4 samples), Figure 9 (beam search, the parent of every beam at every step of the real run of Part 4)
     and the copy-on-write trace of Part 6. Each replay must give the numbers saved in results/part4.json and
     results/part6.json.
  3. sched: the scheduler (minivllm/scheduler.py) with a stub engine (the loop of minivllm/engine.py without the
     model). The case of Part 6 (6 requests, 12 blocks of 16) must give the same timeline as results/part6.json.
     SwapScheduler adds preemption by swapping (§4.5): the blocks of a preempted request move to CPU memory and
     come back later, oldest first; no new request starts while one is swapped out.
Run: ~/.venvs/attn/bin/python code/papers/vllm/demo/make_reference.py
"""
import json, math, os, random, sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from minivllm.attention import paged_attention_eq4                      # noqa: E402
from minivllm.block_manager import BlockManager, BlockTable              # noqa: E402
from minivllm.scheduler import Scheduler, SchedulerOutput                # noqa: E402
from minivllm.sequence import FINISHED, RUNNING, WAITING, SamplingParams, Sequence, SequenceGroup  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), 'results')
OUT = {}
lines = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    lines.append(s)


# ---------------------------------------------------------------- 1. Eq. 4
log('== 1. PagedAttention, Eq. 4 (minivllm) against scaled_dot_product_attention on a contiguous copy (float64)')
cases, worst = [], 0.0
for seed in range(8):
    g = torch.Generator().manual_seed(seed)
    H, D = (1, 2) if seed < 2 else (2, 4)
    B = [2, 1, 2, 3, 4, 4, 2, 3][seed]
    n = [3, 5, 7, 8, 9, 12, 6, 10][seed]
    nb = -(-n // B)
    num_blocks = nb + 3
    table = torch.randperm(num_blocks, generator=g)[:nb]                  # scattered physical blocks
    r = lambda *s: torch.round(torch.randn(*s, generator=g, dtype=torch.float64) * 100) / 100
    q, kb, vb = r(H, D), r(num_blocks, B, H, D), r(num_blocks, B, H, D)
    o = paged_attention_eq4(q, kb, vb, table, n)
    K = torch.cat([kb[b] for b in table])[:n]
    V = torch.cat([vb[b] for b in table])[:n]
    lib = F.scaled_dot_product_attention(q[:, None, :], K.transpose(0, 1), V.transpose(0, 1))[:, 0]
    d = (o - lib).abs().max().item()
    worst = max(worst, d)
    cases.append(dict(H=H, D=D, B=B, n=n, table=table.tolist(), q=q.tolist(), k=kb.tolist(), v=vb.tolist(),
                      out=o.tolist(), lib=lib.tolist()))
    log(f'  case {seed}: {H} head(s) of {D}, block size {B}, {n} tokens in physical blocks {table.tolist()}: '
        f'max |Eq. 4 - SDPA| {d:.1e}')
log(f'  worst {worst:.1e}')
p3 = json.load(open(os.path.join(RES, 'part3.json')))
OUT['eq4'] = {'cases': cases, 'worst': worst, 'tiny': p3['tiny']}


# ---------------------------------------------------------------- 2. block tables, sharing, copy-on-write
log('')
log('== 2. Block manager replays (minivllm/block_manager.py) against the saved runs')
p4 = json.load(open(os.path.join(RES, 'part4.json')))
p6 = json.load(open(os.path.join(RES, 'part6.json')))


def snapshot(bm, ids):
    return {'tables': [list(bm.tables[i].blocks) for i in ids], 'tokens': [bm.tables[i].num_tokens for i in ids],
            'ref': {b: bm.allocator.ref_count[b] for i in ids for b in bm.tables[i].blocks},
            'held': bm.blocks_held(), 'unshared': bm.blocks_without_sharing()}


def sampling_replay(prompt_len, n, T, B, num_blocks=512):
    """Figure 8: the prompt once, n forks, then every sample appends one token per step (T tokens each)."""
    bm = BlockManager(num_blocks, B)
    bm.allocate('p', prompt_len)
    ids = [f's{i}' for i in range(n)]
    for s in ids:
        bm.fork('p', s)
    bm.free('p')
    steps, snaps, cows = [], [snapshot(bm, ids)], 0
    for t in range(T - 1):                                  # the last token of each sample is never stored
        for s in ids:
            bm.append_slot(s)
        cows += len(bm.copies)
        snaps.append({**snapshot(bm, ids), 'copies': bm.copies})
        bm.copies = []
        steps.append([bm.blocks_held(), bm.blocks_without_sharing()])
    return steps, snaps, cows


def beam_replay(prompt_len, history, B, num_blocks=1024):
    """Figure 9: at every step each new beam forks its parent, the old beams are freed, the new token appended."""
    bm = BlockManager(num_blocks, B)
    bm.allocate('b0', prompt_len)
    beams, nid, steps, snaps, cows = ['b0'], 0, [], [], 0
    for t, parents in enumerate(history):
        new = []
        for p in parents:
            nid += 1
            bm.fork(beams[p], f'b{nid}')
            new.append(f'b{nid}')
        for b in beams:
            bm.free(b)
        beams = new
        if t == len(history) - 1:
            break
        for b in beams:
            bm.append_slot(b)
        cows += len(bm.copies)
        snaps.append({**snapshot(bm, beams), 'copies': bm.copies, 'parents': parents})
        bm.copies = []
        steps.append([bm.blocks_held(), bm.blocks_without_sharing()])
    return steps, snaps, cows


f8 = p4['fig8']
s8, snaps8, cow8 = sampling_replay(f8['prompt_len'], 4, 24, 4)
log(f'  Figure 8 (4 samples, prompt {f8["prompt_len"]} tokens, blocks of 4, 24 tokens): (held, without sharing) '
    f'equal to part4.json at all {len(s8)} steps: {s8 == f8["steps"]}; copy-on-write copies {cow8} (part4.json: {f8["cow"]})')
f9 = p4['fig9']
s9, snaps9, cow9 = beam_replay(f9['prompt_len'], f9['history'], 4)
log(f'  Figure 9 (beam search, 4 beams, the saved parents): equal to part4.json at all {len(s9)} steps: '
    f'{s9 == f9["steps"]}; copy-on-write copies {cow9} (part4.json: {f9["cow"]})')
assert s8 == f8['steps'] and s9 == f9['steps'] and cow8 == f8['cow'] and cow9 == f9['cow']
OUT['blocks'] = {'fig8': {'prompt_len': f8['prompt_len'], 'n': 4, 'T': 24, 'B': 4, 'steps': s8, 'cow': cow8,
                          'snaps': snaps8[:4]},
                 'fig9': {'prompt_len': f9['prompt_len'], 'history': f9['history'], 'B': 4, 'steps': s9, 'cow': cow9,
                          'contiguous_copy': f9['contiguous_copy'], 'snaps': snaps9}}


# ---------------------------------------------------------------- 3. the scheduler with a stub engine
SWAPPED = 'swapped'


class SwapScheduler(Scheduler):
    """minivllm's scheduler with the other preemption of §4.5: swapping. A preempted request's blocks are copied to
    CPU memory (all or nothing) and its sequences keep their tokens. In each step without a preemption the swapped
    requests come back first, oldest first, if their blocks and one new block per sequence fit; no new request
    starts while any request is swapped out."""

    def __init__(self, bm, max_num_seqs=256, max_prefill_tokens=4096):
        super().__init__(bm, max_num_seqs, max_prefill_tokens)
        self.swapped, self.cpu = [], {}
        self.cpu_blocks = self.cpu_max = self.swap_out = self.swap_in = 0

    def has_work(self):
        return bool(self.waiting or self.running or self.swapped)

    def preempt(self, group):
        seqs = group.unfinished()
        order = sorted({b for s in seqs for b in self.bm.tables[s.seq_id].blocks})
        self.cpu[group.request_id] = ([(s.seq_id, [order.index(b) for b in self.bm.tables[s.seq_id].blocks],
                                        self.bm.tables[s.seq_id].num_tokens) for s in seqs], len(order))
        for s in seqs:
            self.bm.free(s.seq_id)
            s.status = SWAPPED
        self.running.remove(group)
        i = 0
        while i < len(self.swapped) and self.swapped[i].arrival < group.arrival:
            i += 1
        self.swapped.insert(i, group)
        self.cpu_blocks += len(order)
        self.cpu_max = max(self.cpu_max, self.cpu_blocks)
        self.swap_out += len(order)
        self.num_preemptions += 1

    def bring_back(self, group):
        seqs, nblocks = self.cpu.pop(group.request_id)
        fresh = [self.bm.allocator.allocate() for _ in range(nblocks)]
        seen = set()
        for sid, idx, ntok in seqs:
            blocks = [fresh[i] for i in idx]
            for b in blocks:
                if b in seen:
                    self.bm.allocator.share(b)
                seen.add(b)
            self.bm.tables[sid] = BlockTable(blocks, ntok)
        for s in group.unfinished():
            s.status = RUNNING
        self.cpu_blocks -= nblocks
        self.swap_in += nblocks

    def schedule(self):
        out = SchedulerOutput()
        out.swapped_in = []
        self.running.sort(key=lambda g: g.arrival)
        queue = list(self.running)
        while queue:                                   # 1. running requests, as in minivllm (victims are swapped)
            g = queue.pop(0)
            seq_ids = [s.seq_id for s in g.unfinished()]
            while not self.bm.can_append(seq_ids):
                victim = queue.pop() if queue else g
                self.preempt(victim)
                out.preempted.append(victim)
                if victim is g:
                    break
            else:
                out.decode += [(s, self.bm.append_slot(s.seq_id)) for s in g.unfinished()]
        num_seqs = sum(len(g.unfinished()) for g in self.running)
        while self.swapped and not out.preempted:      # 2. swapped requests come back, oldest first
            g = self.swapped[0]
            nseq = len(g.unfinished())
            if self.cpu[g.request_id][1] + nseq > self.bm.allocator.num_free or num_seqs + nseq > self.max_num_seqs:
                break
            self.swapped.pop(0)
            self.bring_back(g)
            self.running.append(g)
            out.swapped_in.append(g)
            num_seqs += nseq
            out.decode += [(s, self.bm.append_slot(s.seq_id)) for s in g.unfinished()]
        budget = self.max_prefill_tokens               # 3. new requests, as in minivllm, if none is swapped out
        while self.waiting and not out.preempted and not self.swapped:
            g = self.waiting[0]
            lengths = [len(s.token_ids) for s in g.unfinished()]
            if g.first_step is None and g.params.n > 1:
                lengths += lengths[:1] * (g.params.n - 1)
            if (num_seqs + len(lengths) > self.max_num_seqs or sum(lengths) > budget
                    or not self.bm.can_allocate(lengths)):
                break
            self.waiting.popleft()
            budget -= sum(len(s.token_ids) for s in g.unfinished())
            num_seqs += len(lengths)
            for s in g.unfinished():
                out.prefill.append((s, self.bm.allocate(s.seq_id, len(s.token_ids))))
                s.status = RUNNING
            self.running.append(g)
        out.copies, self.bm.copies = self.bm.copies, []
        return out


class StubEngine:
    """minivllm/engine.py's step() without the model: every scheduled sequence writes one token (id 0).
    Requests join at their arrival step; ignore_eos is on, so each stops after max_tokens new tokens."""

    def __init__(self, num_blocks, block_size, policy='recompute', max_num_seqs=256):
        self.bm = BlockManager(num_blocks, block_size)
        self.scheduler = (Scheduler if policy == 'recompute' else SwapScheduler)(self.bm, max_num_seqs)
        self.next_id, self.step_no, self.groups, self.pending = 0, 0, [], []

    def add(self, prompt_len, max_tokens, n=1, at=0):
        self.pending.append((at, prompt_len, max_tokens, n))

    def _new_seq(self, token_ids, prompt_len, group):
        s = Sequence(self.next_id, token_ids, prompt_len, group)
        self.next_id += 1
        return s

    def _arrive(self):
        while self.pending and self.pending[0][0] <= self.step_no:
            _, p, m, n = self.pending.pop(0)
            g = SequenceGroup(len(self.groups), SamplingParams(n=n, max_tokens=m, ignore_eos=True), len(self.groups))
            g.seqs.append(self._new_seq([1] * p, p, g))
            self.groups.append(g)
            self.scheduler.add(g)

    def _sample(self, seq):
        seq.token_ids.append(0)
        if len(seq.output_ids) >= seq.group.params.max_tokens:
            seq.status = FINISHED
            self.bm.free(seq.seq_id)

    def step(self):
        self._arrive()
        out = self.scheduler.schedule()
        rec = {'step': self.step_no, 'prefill': [[s.group.request_id, len(sl)] for s, sl in out.prefill],
               'decode': len(out.decode), 'preempted': [g.request_id for g in out.preempted],
               'swapped_in': [g.request_id for g in getattr(out, 'swapped_in', [])], 'copies': len(out.copies)}
        if not out.prefill and not out.decode and self.scheduler.has_work():
            raise RuntimeError('a request does not fit in the KV cache even when it runs alone')
        for seq in [s for s, _ in out.prefill] + [s for s, _ in out.decode]:
            seq.num_cached = len(seq.token_ids)
            g = seq.group
            if g.first_step is None:
                g.first_step = self.step_no
                for _ in range(g.params.n - 1):
                    child = self._new_seq(seq.token_ids, seq.prompt_len, g)
                    child.num_cached, child.status = seq.num_cached, RUNNING
                    self.bm.fork(seq.seq_id, child.seq_id)
                    g.seqs.append(child)
                    self._sample(child)
            self._sample(seq)
        for g in list(self.scheduler.running):
            if not g.unfinished():
                g.finish_step = self.step_no
                self.scheduler.running.remove(g)
        sch = self.scheduler
        rec.update(running=[g.request_id for g in sch.running], waiting=[g.request_id for g in sch.waiting],
                   swapped=[g.request_id for g in getattr(sch, 'swapped', [])], free=self.bm.allocator.num_free,
                   held=self.bm.blocks_held(), tokens=self.bm.tokens_stored(),
                   tables={str(s.seq_id): list(self.bm.tables[s.seq_id].blocks)
                           for g in sch.running for s in g.unfinished()})
        self.step_no += 1
        return rec

    def run(self, limit=5000):
        trace = []
        while (self.scheduler.has_work() or self.pending) and self.step_no < limit:
            trace.append(self.step())
        s = self.scheduler
        return {'trace': trace, 'steps': self.step_no, 'preemptions': s.num_preemptions,
                'swap_out': getattr(s, 'swap_out', 0), 'swap_in': getattr(s, 'swap_in', 0),
                'cpu_max': getattr(s, 'cpu_max', 0),
                'finish': [g.finish_step for g in self.groups]}


log('')
log('== 3. Scheduler (minivllm/scheduler.py) with a stub engine')
pre = p6['preempt']
eng = StubEngine(12, 16)
for p in pre['prompt_lens']:
    eng.add(p, 64)
res = eng.run()
tl = [{'running': r['running'], 'waiting': r['waiting'], 'free': r['free']} for r in res['trace']]
same = tl == pre['timeline']
log(f'  Part 6 case (prompts {pre["prompt_lens"]}, 64 tokens each, 12 blocks of 16): {res["steps"]} steps, '
    f'{res["preemptions"]} preemptions; the same running, waiting and free blocks as part6.json at every step: {same}')
assert same and res['steps'] == pre['steps'] and res['preemptions'] == pre['preemptions']

rng = random.Random(7)
CASES = {'part6': dict(blocks=12, bs=16, reqs=[dict(p=p, o=64, n=1, at=0) for p in pre['prompt_lens']])}
CASES['arrivals'] = dict(blocks=16, bs=4, reqs=[dict(p=rng.randint(3, 12), o=rng.randint(4, 30), n=1, at=2 * i)
                                                 for i in range(10)])
CASES['samples'] = dict(blocks=20, bs=4, reqs=[dict(p=rng.randint(4, 10), o=rng.randint(6, 20), n=rng.choice([1, 2, 3]),
                                                    at=3 * i) for i in range(8)])
sched = {}
for name, c in CASES.items():
    for policy in ('recompute', 'swap'):
        e = StubEngine(c['blocks'], c['bs'], policy)
        for r in c['reqs']:
            e.add(r['p'], r['o'], r['n'], r['at'])
        res = e.run()
        sched[f'{name}/{policy}'] = {'case': c, 'policy': policy, **res}
        log(f'  {name:<9} {policy:<9}: {res["steps"]:>4} steps, {res["preemptions"]:>2} preemptions, '
            f'{res["swap_out"]:>3} blocks swapped out, at most {res["cpu_max"]} in CPU memory')
OUT['sched'] = sched

json.dump(OUT, open(os.path.join(HERE, 'results', 'reference.json'), 'w'))
open(os.path.join(HERE, 'results', 'reference_stdout.txt'), 'w').write('\n'.join(lines) + '\n')
