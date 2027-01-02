/* The vLLM demo's engine: a line-by-line TypeScript copy of our from-scratch minivllm package
   (code/papers/vllm/minivllm), so the reader can run it in the browser.
     BlockAllocator, BlockTable, BlockManager  <- minivllm/block_manager.py (§4.2 to §4.4)
     pagedAttentionEq4                         <- minivllm/attention.py, paged_attention_eq4 (§4.1)
     Scheduler                                 <- minivllm/scheduler.py (§4.5, preemption by recomputation)
                                                  plus swapping, as SwapScheduler in code/papers/vllm/demo/make_reference.py
     StubEngine                                <- minivllm/engine.py step() without the model: each sequence writes one token
   ContiguousEngine is the baseline of §3.1 for the "waste" view: one chunk per request, booked when it starts.
   code/papers/vllm/demo/check_browser.mjs runs these against the Python originals on fixed cases. */

/** Integer division that rounds up: how many blocks of size b hold a tokens. */
export const cdiv = (a: number, b: number) => Math.ceil(a / b)

/** A small seeded random generator (mulberry32), so a "shuffle" gives the same result on every machine. */
export function rng(seed: number) {
  let a = seed >>> 0
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}
export function shuffled(n: number, seed: number) {
  const r = rng(seed), a = Array.from({ length: n }, (_, i) => i)
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]] }
  return a
}

export class BlockAllocator {
  numBlocks: number
  freeList: number[]
  refCount: number[]
  /** order: the order in which free blocks are handed out (default 0, 1, 2, ..., as in minivllm). */
  constructor(numBlocks: number, order?: number[]) {
    this.numBlocks = numBlocks
    this.freeList = order ? [...order].reverse() : Array.from({ length: numBlocks }, (_, i) => numBlocks - 1 - i) // pop() hands out block 0 first
    this.refCount = new Array(numBlocks).fill(0)
  }
  allocate(): number {
    const b = this.freeList.pop()
    if (b === undefined) throw new Error('no free KV block')
    this.refCount[b] = 1
    return b
  }
  /** One more logical block points at this physical block. */
  share(b: number) { this.refCount[b] += 1 }
  /** One logical block lets go; the block is free again when nobody points at it. */
  free(b: number) {
    this.refCount[b] -= 1
    if (this.refCount[b] === 0) this.freeList.push(b)
  }
  get numFree() { return this.freeList.length }
}

/** The block table of one sequence (Figure 6): logical block j lives in physical block blocks[j]. */
export class BlockTable {
  blocks: number[]
  numTokens: number
  constructor(blocks: number[] = [], numTokens = 0) { this.blocks = blocks; this.numTokens = numTokens }
  filled(j: number, B: number) { return Math.min(B, this.numTokens - j * B) }
  slot(pos: number, B: number) { return this.blocks[Math.floor(pos / B)] * B + (pos % B) }
}

export type SeqId = number | string

export class BlockManager {
  readonly paged = true
  blockSize: number
  allocator: BlockAllocator
  tables = new Map<SeqId, BlockTable>()
  copies: [number, number][] = []
  constructor(numBlocks: number, blockSize: number, order?: number[]) {
    this.blockSize = blockSize
    this.allocator = new BlockAllocator(numBlocks, order)
  }
  canAllocate(lengths: number[]) {
    return lengths.reduce((s, n) => s + cdiv(n, this.blockSize), 0) <= this.allocator.numFree
  }
  /** Does the next token of this sequence need a fresh block (last block full, or shared)? */
  needsBlock(id: SeqId) {
    const t = this.tables.get(id)!
    if (t.numTokens % this.blockSize === 0) return true
    return this.allocator.refCount[t.blocks[t.blocks.length - 1]] > 1
  }
  /** Are there enough free blocks for the next token of each of these sequences? k owners of one shared block need k - 1 copies. */
  canAppend(ids: SeqId[]) {
    let need = 0
    const writers = new Map<number, number>() // a last block -> how many of these sequences write into it
    for (const id of ids) {
      const t = this.tables.get(id)!
      if (t.numTokens % this.blockSize === 0) need += 1
      else { const last = t.blocks[t.blocks.length - 1]; writers.set(last, (writers.get(last) ?? 0) + 1) }
    }
    for (const [b, k] of writers) need += Math.min(k, this.allocator.refCount[b] - 1)
    return need <= this.allocator.numFree
  }
  /** Prompt phase: book only the blocks the prompt fills. Returns the prompt's slots. */
  allocate(id: SeqId, numTokens: number) {
    const blocks = Array.from({ length: cdiv(numTokens, this.blockSize) }, () => this.allocator.allocate())
    const t = new BlockTable(blocks, numTokens)
    this.tables.set(id, t)
    return Array.from({ length: numTokens }, (_, p) => t.slot(p, this.blockSize))
  }
  /** The slot of the next token: a new block when the last is full, a copy when the last is shared. */
  appendSlot(id: SeqId) {
    const t = this.tables.get(id)!, B = this.blockSize
    if (t.numTokens % B === 0) t.blocks.push(this.allocator.allocate())
    else {
      const last = t.blocks[t.blocks.length - 1]
      if (this.allocator.refCount[last] > 1) { // copy-on-write
        const fresh = this.allocator.allocate()
        this.copies.push([last, fresh])
        this.allocator.free(last)
        t.blocks[t.blocks.length - 1] = fresh
      }
    }
    const slot = t.slot(t.numTokens, B)
    t.numTokens += 1
    return slot
  }
  /** A new sequence that shares every block of its parent (parallel sampling, beam search). */
  fork(parent: SeqId, child: SeqId) {
    const p = this.tables.get(parent)!
    for (const b of p.blocks) this.allocator.share(b)
    this.tables.set(child, new BlockTable([...p.blocks], p.numTokens))
  }
  free(id: SeqId) {
    const t = this.tables.get(id)!
    this.tables.delete(id)
    for (const b of t.blocks) this.allocator.free(b)
  }
  blocksHeld() { return this.allocator.numBlocks - this.allocator.numFree }
  blocksWithoutSharing() { let s = 0; for (const t of this.tables.values()) s += cdiv(t.numTokens, this.blockSize); return s }
  tokensStored() { let s = 0; for (const t of this.tables.values()) s += t.numTokens; return s }
}

// ---------------------------------------------------------------- PagedAttention, Eq. 4
export type Vec = number[]
export type Eq4Block = { j: number; phys: number; n: number; scores: number[][]; exps: number[][]; sum: number[]; weights: number[][]; contrib: number[][] }
/** Eq. 4 for one query: q (H x D), blocks (num_blocks x B x H x D), the block table, tokens 1..n.
 *  shift = true subtracts the largest score before exp(), as minivllm does; it changes no result. */
export function pagedAttentionEq4(q: Vec[], kBlocks: Vec[][][], vBlocks: Vec[][][], table: number[], n: number, shift = true) {
  const H = q.length, D = q[0].length, B = kBlocks[0].length
  const nBlocks = cdiv(n, B)
  const scores: number[][][] = [] // [block][head][token]
  for (let j = 0; j < nBlocks; j++) {
    const K = kBlocks[table[j]]
    const nj = Math.min(B, n - j * B)
    scores.push(q.map((qh, h) => Array.from({ length: nj }, (_, b) => qh.reduce((s, x, d) => s + x * K[b][h][d], 0) / Math.sqrt(D))))
  }
  const m = Array.from({ length: H }, (_, h) => shift ? Math.max(...scores.flatMap((s) => s[h])) : 0)
  const total = Array.from({ length: H }, (_, h) => scores.reduce((t, s) => t + s[h].reduce((a, x) => a + Math.exp(x - m[h]), 0), 0))
  const out = q.map(() => new Array(D).fill(0))
  const blocks: Eq4Block[] = scores.map((s, j) => {
    const V = vBlocks[table[j]]
    const exps = s.map((row, h) => row.map((x) => Math.exp(x - m[h])))
    const weights = exps.map((row, h) => row.map((e) => e / total[h]))
    const contrib = weights.map((row, h) => Array.from({ length: D }, (_, d) => row.reduce((a, w, b) => a + w * V[b][h][d], 0)))
    contrib.forEach((c, h) => c.forEach((x, d) => { out[h][d] += x }))
    return { j, phys: table[j], n: s[0].length, scores: s, exps, sum: exps.map((r) => r.reduce((a, x) => a + x, 0)), weights, contrib }
  })
  return { out, blocks, total, m }
}

/** Ordinary attention on a contiguous copy, for the comparison: softmax(q K^T / sqrt(d)) V per head. */
export function plainAttention(q: Vec[], K: Vec[][], V: Vec[][]) {
  const D = q[0].length
  return q.map((qh, h) => {
    const s = K.map((k) => qh.reduce((a, x, d) => a + x * k[h][d], 0) / Math.sqrt(D))
    const mx = Math.max(...s)
    const e = s.map((x) => Math.exp(x - mx))
    const z = e.reduce((a, x) => a + x, 0)
    return Array.from({ length: D }, (_, d) => e.reduce((a, w, t) => a + (w / z) * V[t][h][d], 0))
  })
}

// ---------------------------------------------------------------- requests, the scheduler and the engine
export const WAITING = 'waiting', RUNNING = 'running', FINISHED = 'finished', SWAPPED = 'swapped'
export type Status = typeof WAITING | typeof RUNNING | typeof FINISHED | typeof SWAPPED

export class Sequence {
  seqId: number; tokens: number; promptLen: number; group: SeqGroup; numCached = 0; status: Status = WAITING
  constructor(seqId: number, tokens: number, promptLen: number, group: SeqGroup) {
    this.seqId = seqId; this.tokens = tokens; this.promptLen = promptLen; this.group = group
  }
  get outputLen() { return this.tokens - this.promptLen }
}

export class SeqGroup {
  requestId: number; n: number; maxTokens: number; arrival: number
  seqs: Sequence[] = []; firstStep: number | null = null; finishStep: number | null = null
  constructor(requestId: number, n: number, maxTokens: number, arrival: number) {
    this.requestId = requestId; this.n = n; this.maxTokens = maxTokens; this.arrival = arrival
  }
  unfinished() { return this.seqs.filter((s) => s.status !== FINISHED) }
}

export type Policy = 'recompute' | 'swap'
type CpuCopy = { seqs: [number, number[], number][]; nblocks: number }
export type SchedOut = { prefill: [Sequence, number[]][]; decode: [Sequence, number][]; copies: [number, number][]; preempted: SeqGroup[]; swappedIn: SeqGroup[]; swapBlocksOut: number; swapBlocksIn: number }

export class Scheduler {
  bm: BlockManager; policy: Policy; maxNumSeqs: number; maxPrefillTokens: number
  waiting: SeqGroup[] = []; running: SeqGroup[] = []; swapped: SeqGroup[] = []
  numPreemptions = 0
  cpu = new Map<number, CpuCopy>(); cpuBlocks = 0; cpuMax = 0; swapOut = 0; swapIn = 0
  constructor(bm: BlockManager, policy: Policy = 'recompute', maxNumSeqs = 256, maxPrefillTokens = 4096) {
    this.bm = bm; this.policy = policy; this.maxNumSeqs = maxNumSeqs; this.maxPrefillTokens = maxPrefillTokens
  }
  add(g: SeqGroup) { this.waiting.push(g) }
  hasWork() { return this.waiting.length > 0 || this.running.length > 0 || this.swapped.length > 0 }

  preempt(g: SeqGroup) {
    if (this.policy === 'swap') return this.swapOutGroup(g)
    // Recomputation: free every block of the group (all or nothing) and queue it again in arrival order.
    for (const s of g.unfinished()) { this.bm.free(s.seqId); s.numCached = 0; s.status = WAITING }
    this.running.splice(this.running.indexOf(g), 1)
    let i = 0
    while (i < this.waiting.length && this.waiting[i].arrival < g.arrival) i++
    this.waiting.splice(i, 0, g)
    this.numPreemptions += 1
  }

  /** Swapping: copy the group's blocks to CPU memory, keep its tokens, and bring it back later. */
  swapOutGroup(g: SeqGroup) {
    const seqs = g.unfinished()
    const order = [...new Set(seqs.flatMap((s) => this.bm.tables.get(s.seqId)!.blocks))].sort((a, b) => a - b)
    this.cpu.set(g.requestId, {
      seqs: seqs.map((s) => { const t = this.bm.tables.get(s.seqId)!; return [s.seqId, t.blocks.map((b) => order.indexOf(b)), t.numTokens] }),
      nblocks: order.length,
    })
    for (const s of seqs) { this.bm.free(s.seqId); s.status = SWAPPED }
    this.running.splice(this.running.indexOf(g), 1)
    let i = 0
    while (i < this.swapped.length && this.swapped[i].arrival < g.arrival) i++
    this.swapped.splice(i, 0, g)
    this.cpuBlocks += order.length
    this.cpuMax = Math.max(this.cpuMax, this.cpuBlocks)
    this.swapOut += order.length
    this.numPreemptions += 1
  }

  bringBack(g: SeqGroup) {
    const c = this.cpu.get(g.requestId)!
    this.cpu.delete(g.requestId)
    const fresh = Array.from({ length: c.nblocks }, () => this.bm.allocator.allocate())
    const seen = new Set<number>()
    for (const [sid, idx, ntok] of c.seqs) {
      const blocks = idx.map((i) => fresh[i])
      for (const b of blocks) { if (seen.has(b)) this.bm.allocator.share(b); seen.add(b) }
      this.bm.tables.set(sid, new BlockTable(blocks, ntok))
    }
    for (const s of g.unfinished()) s.status = RUNNING
    this.cpuBlocks -= c.nblocks
    this.swapIn += c.nblocks
  }

  /** The work of one iteration: running requests first (oldest first), then swapped ones, then new ones. */
  schedule(): SchedOut {
    const out: SchedOut = { prefill: [], decode: [], copies: [], preempted: [], swappedIn: [], swapBlocksOut: 0, swapBlocksIn: 0 }
    // 1. Each running sequence needs a slot for the token it feeds now. When blocks run out, preempt the request
    //    that arrived last, until the older ones fit.
    this.running.sort((a, b) => a.arrival - b.arrival)
    const queue = [...this.running]
    while (queue.length) {
      const g = queue.shift()!
      const ids = g.unfinished().map((s) => s.seqId)
      let selfOut = false
      while (!this.bm.canAppend(ids)) {
        const victim = queue.length ? queue.pop()! : g
        const before = this.swapOut
        this.preempt(victim)
        out.swapBlocksOut += this.swapOut - before
        out.preempted.push(victim)
        if (victim === g) { selfOut = true; break }
      }
      if (!selfOut) for (const s of g.unfinished()) out.decode.push([s, this.bm.appendSlot(s.seqId)])
    }
    let numSeqs = this.running.reduce((a, g) => a + g.unfinished().length, 0)
    // 2. (swapping only) swapped requests come back first, oldest first, with one new block per sequence.
    while (this.swapped.length && !out.preempted.length) {
      const g = this.swapped[0]
      const nseq = g.unfinished().length
      if (this.cpu.get(g.requestId)!.nblocks + nseq > this.bm.allocator.numFree || numSeqs + nseq > this.maxNumSeqs) break
      this.swapped.shift()
      out.swapBlocksIn += this.cpu.get(g.requestId)!.nblocks
      this.bringBack(g)
      this.running.push(g)
      out.swappedIn.push(g)
      numSeqs += nseq
      for (const s of g.unfinished()) out.decode.push([s, this.bm.appendSlot(s.seqId)])
    }
    // 3. Admit waiting requests in arrival order while their tokens fit. Not in a step that preempted.
    let budget = this.maxPrefillTokens
    while (this.waiting.length && !out.preempted.length && !this.swapped.length) {
      const g = this.waiting[0]
      const lengths = g.unfinished().map((s) => s.tokens)
      if (g.firstStep === null && g.n > 1) for (let k = 0; k < g.n - 1; k++) lengths.push(lengths[0]) // samples not forked yet
      if (numSeqs + lengths.length > this.maxNumSeqs || lengths.reduce((a, x) => a + x, 0) > budget || !this.bm.canAllocate(lengths)) break
      this.waiting.shift()
      budget -= g.unfinished().reduce((a, s) => a + s.tokens, 0)
      numSeqs += lengths.length
      for (const s of g.unfinished()) {
        out.prefill.push([s, this.bm.allocate(s.seqId, s.tokens)])
        s.status = RUNNING
      }
      this.running.push(g)
    }
    out.copies = this.bm.copies
    this.bm.copies = []
    return out
  }
}

export type ReqSpec = { p: number; o: number; n?: number; at?: number }
/** The memory at one moment, enough to draw it: the block table and the token count of every sequence on the GPU,
 *  the request of each sequence, blocks held by another job (the page's "take blocks" button) and blocks in CPU memory. */
export type Frame = {
  tables: Record<string, number[]>; toks: Record<string, number>; owner: Record<string, number>
  taken: number[]; cpu: [number, number][]; running: number[]; waiting: number[]; swapped: number[]; free: number
}
/** Something the reader did by hand between two steps (not part of minivllm). */
export type Manual = { step: number; kind: 'add' | 'end' | 'fork' | 'take' | 'give'; r?: number; n?: number; out?: number[] }
export type StepRecord = Frame & {
  ran: number[]; finished: number[]
  step: number; prefill: [number, number][]; decode: number; preempted: number[]; swappedIn: number[]; copies: number
  held: number; tokens: number; written: number; recomputed: number; ms: number; swapOut: number; swapIn: number
}

/** A step-time model for the clock: Part 5's fit to OPT-125M on our laptop (code/papers/vllm/results/part5.json, "step").
 *  Swapping costs the measured time to copy one block out or in (part5.json, "swap"), for the same model and laptop. */
export type Clock = { a: number; b: number; c: number; e: number; swapOutMs: (B: number) => number; swapInMs: (B: number) => number }

/** minivllm/engine.py's step() without the model: every scheduled sequence writes one token. Requests join at their
 *  arrival step and stop after o new tokens (ignore_eos). */
export class StubEngine {
  bm: BlockManager; scheduler: Scheduler; nextId = 0; stepNo = 0
  /** Every request, by id: the fixed ones first, then the ones the reader adds. */
  specs: ReqSpec[]
  groups: SeqGroup[] = []; pending: number[]
  records: StepRecord[] = []
  clock?: Clock; elapsed = 0
  /** Hand controls of the page (not in minivllm): blocks held by another job, and the list of what the reader did. */
  taken: number[] = []; manual: Manual[] = []
  constructor(numBlocks: number, blockSize: number, reqs: ReqSpec[], policy: Policy = 'recompute', clock?: Clock, maxNumSeqs = 256) {
    this.bm = new BlockManager(numBlocks, blockSize)
    this.scheduler = new Scheduler(this.bm, policy, maxNumSeqs)
    this.specs = reqs.map((r) => ({ ...r }))
    this.pending = reqs.map((_, idx) => idx)
    this.clock = clock
  }
  private newSeq(tokens: number, promptLen: number, g: SeqGroup) {
    const s = new Sequence(this.nextId++, tokens, promptLen, g)
    return s
  }
  group(id: number) { return this.groups.find((g) => g.requestId === id) }
  private arrive() {
    while (this.pending.length && (this.specs[this.pending[0]].at ?? 0) <= this.stepNo) {
      const idx = this.pending.shift()!, r = this.specs[idx]
      const g = new SeqGroup(idx, r.n ?? 1, r.o, this.groups.length)
      g.seqs.push(this.newSeq(r.p, r.p, g))
      this.groups.push(g)
      this.scheduler.add(g)
    }
  }
  private sample(s: Sequence) {
    s.tokens += 1
    if (s.outputLen >= s.group.maxTokens) { s.status = FINISHED; this.bm.free(s.seqId) }
  }
  done() { return !this.scheduler.hasWork() && !this.pending.length }

  // ---- hand controls (the page's buttons; minivllm has none of these)
  /** A new request joins the queue at the next step. Returns its id. */
  addRequest(p: number, o: number, n = 1) {
    const idx = this.specs.length
    this.specs.push({ p, o, n, at: this.stepNo })
    let i = 0
    while (i < this.pending.length && (this.specs[this.pending[i]].at ?? 0) <= this.stepNo) i++
    this.pending.splice(i, 0, idx)
    this.manual.push({ step: this.stepNo, kind: 'add', r: idx })
    return idx
  }
  /** The user closes the request: its blocks are free at once. */
  endRequest(id: number) {
    const g = this.group(id), sch = this.scheduler
    if (!g || g.finishStep !== null) return false
    if (sch.running.includes(g)) { for (const s of g.unfinished()) this.bm.free(s.seqId); sch.running.splice(sch.running.indexOf(g), 1) }
    else if (sch.swapped.includes(g)) { sch.cpuBlocks -= sch.cpu.get(id)!.nblocks; sch.cpu.delete(id); sch.swapped.splice(sch.swapped.indexOf(g), 1) }
    else sch.waiting.splice(sch.waiting.indexOf(g), 1)
    for (const s of g.seqs) s.status = FINISHED
    g.finishStep = this.stepNo
    this.manual.push({ step: this.stepNo, kind: 'end', r: id })
    return true
  }
  /** One more answer for a running request: a new sequence that shares every block of the first one (fork). */
  forkRequest(id: number) {
    const g = this.group(id)
    if (!g || !this.scheduler.running.includes(g)) return false
    const s = g.unfinished()[0]
    const child = this.newSeq(s.tokens, s.promptLen, g)
    child.numCached = s.numCached; child.status = RUNNING
    this.bm.fork(s.seqId, child.seqId)
    g.seqs.push(child)
    g.n += 1
    this.manual.push({ step: this.stepNo, kind: 'fork', r: id })
    return true
  }
  /** Memory pressure by hand: another job takes k blocks. When too few are free, the newest running requests are
   *  preempted first, as the scheduler would do. */
  takeBlocks(k: number) {
    const sch = this.scheduler, out: number[] = []
    while (this.bm.allocator.numFree < k && sch.running.length) {
      const victim = [...sch.running].sort((a, b) => a.arrival - b.arrival).at(-1)!
      const before = sch.swapOut
      sch.preempt(victim)
      if (this.clock) this.elapsed += (sch.swapOut - before) * this.clock.swapOutMs(this.bm.blockSize)
      out.push(victim.requestId)
    }
    const n = Math.min(k, this.bm.allocator.numFree)
    for (let i = 0; i < n; i++) this.taken.push(this.bm.allocator.allocate())
    this.manual.push({ step: this.stepNo, kind: 'take', n, out })
    return n
  }
  giveBlocks() {
    const n = this.taken.length
    for (const b of this.taken) this.bm.allocator.free(b)
    this.taken = []
    if (n) this.manual.push({ step: this.stepNo, kind: 'give', n })
    return n
  }
  /** The memory now, for the page to draw. */
  frame(): Frame {
    const sch = this.scheduler
    const tables: Record<string, number[]> = {}, toks: Record<string, number> = {}, owner: Record<string, number> = {}
    for (const g of sch.running) for (const s of g.unfinished()) {
      const t = this.bm.tables.get(s.seqId)
      if (!t) continue
      tables[String(s.seqId)] = [...t.blocks]; toks[String(s.seqId)] = t.numTokens; owner[String(s.seqId)] = g.requestId
    }
    return {
      tables, toks, owner, taken: [...this.taken], cpu: [...sch.cpu.entries()].map(([r, c]) => [r, c.nblocks] as [number, number]),
      running: sch.running.map((g) => g.requestId), waiting: sch.waiting.map((g) => g.requestId), swapped: sch.swapped.map((g) => g.requestId),
      free: this.bm.allocator.numFree,
    }
  }

  step(): StepRecord {
    this.arrive()
    const out = this.scheduler.schedule()
    if (!out.prefill.length && !out.decode.length && this.scheduler.hasWork())
      throw new Error('a request does not fit in the KV cache even when it runs alone')
    const sch = this.scheduler
    let written = 0, recomputed = 0, cached = 0, prefillTokens = 0
    for (const [s, slots] of out.prefill) { prefillTokens += slots.length; if (slots.length > s.promptLen) recomputed += slots.length }
    for (const [s] of out.decode) cached += s.tokens
    const ran = new Set<number>(), finished: number[] = []
    for (const s of [...out.prefill.map(([s]) => s), ...out.decode.map(([s]) => s)]) {
      s.numCached = s.tokens
      const g = s.group
      ran.add(g.requestId)
      if (g.firstStep === null) {
        g.firstStep = this.stepNo
        for (let k = 0; k < g.n - 1; k++) {
          const child = this.newSeq(s.tokens, s.promptLen, g)
          child.numCached = s.numCached; child.status = RUNNING
          this.bm.fork(s.seqId, child.seqId)
          g.seqs.push(child)
          this.sample(child); written++
        }
      }
      this.sample(s); written++
    }
    for (const g of [...sch.running]) if (!g.unfinished().length) { g.finishStep = this.stepNo; finished.push(g.requestId); sch.running.splice(sch.running.indexOf(g), 1) }
    let ms = 0
    if (this.clock && (out.prefill.length || out.decode.length)) {
      const c = this.clock
      ms = 1000 * (c.a + c.b * out.decode.length + c.c * cached + c.e * prefillTokens)
    }
    if (this.clock) ms += out.swapBlocksOut * this.clock.swapOutMs(this.bm.blockSize) + out.swapBlocksIn * this.clock.swapInMs(this.bm.blockSize)
    this.elapsed += ms
    const rec: StepRecord = {
      ...this.frame(), ran: [...ran], finished,
      step: this.stepNo, prefill: out.prefill.map(([s, sl]) => [s.group.requestId, sl.length]), decode: out.decode.length,
      preempted: out.preempted.map((g) => g.requestId), swappedIn: out.swappedIn.map((g) => g.requestId), copies: out.copies.length,
      held: this.bm.blocksHeld(), tokens: this.bm.tokensStored(), written, recomputed, ms,
      swapOut: out.swapBlocksOut, swapIn: out.swapBlocksIn,
    }
    this.records.push(rec)
    this.stepNo += 1
    return rec
  }
  run(limit = 5000) {
    while (!this.done() && this.stepNo < limit) this.step()
    const s = this.scheduler
    return { steps: this.stepNo, preemptions: s.numPreemptions, swapOut: s.swapOut, swapIn: s.swapIn, cpuMax: s.cpuMax, finish: this.groups.map((g) => g.finishStep) }
  }
}

// ---------------------------------------------------------------- the contiguous baseline (§3.1) for the waste view
export type WastePolicy = 'max' | 'pow2' | 'oracle' | 'paged'
export type SlotKind = 'token' | 'reserved' | 'internal' | 'external' | 'free'
export type Slot = { r: number; kind: SlotKind; k: number }
export type WasteFrame = { step: number; slots: Slot[]; running: number[]; waiting: number[]; done: number[]; refusedWithRoom: boolean; count: Record<SlotKind, number> }

const nextPow2 = (x: number) => 2 ** Math.ceil(Math.log2(Math.max(1, x)))
/** The tokens a request stores by the end: its prompt and every answer token but the last, whose keys are never needed. */
export const finalStored = (r: ReqSpec) => r.p + r.o - 1

/** How many slots each policy books for a request when it starts (§3.1, Figure 2). */
export function chunkSize(policy: WastePolicy, r: ReqSpec, maxLen: number) {
  if (policy === 'max') return maxLen
  if (policy === 'pow2') return Math.min(maxLen, nextPow2(finalStored(r)))
  return finalStored(r)
}

/** Serve the requests with one memory of `slots` token slots and record every step.
 *  Contiguous policies: one chunk per request, first fit, booked at the start and freed at the end.
 *  'paged': the StubEngine above with blocks of blockSize slots (preemption by recomputation). */
export function simulateWaste(reqs: ReqSpec[], slots: number, maxLen: number, blockSize: number, policy: WastePolicy, limit = 400): WasteFrame[] {
  const frames: WasteFrame[] = []
  const classify = (r: number, k: number, stored: number): SlotKind => (k < stored ? 'token' : k < finalStored(reqs[r]) ? 'reserved' : 'internal')
  const count = (s: Slot[]) => {
    const c: Record<SlotKind, number> = { token: 0, reserved: 0, internal: 0, external: 0, free: 0 }
    for (const x of s) c[x.kind]++
    return c
  }
  if (policy === 'paged') {
    const nb = Math.floor(slots / blockSize)
    const eng = new StubEngine(nb, blockSize, reqs.map((r) => ({ p: r.p, o: r.o, at: r.at })))
    const done: number[] = []
    while (!eng.done() && eng.stepNo < limit) {
      const rec = eng.step()
      const s: Slot[] = Array.from({ length: nb * blockSize }, () => ({ r: -1, kind: 'free' as SlotKind, k: -1 }))
      for (const g of eng.scheduler.running) {
        const seq = g.seqs[0]
        const t = eng.bm.tables.get(seq.seqId)
        if (!t) continue
        t.blocks.forEach((b, j) => {
          for (let o = 0; o < blockSize; o++) { const k = j * blockSize + o; s[b * blockSize + o] = { r: g.requestId, kind: classify(g.requestId, k, t.numTokens), k } }
        })
      }
      for (const g of eng.groups) if (g.finishStep !== null && !done.includes(g.requestId)) done.push(g.requestId)
      frames.push({ step: rec.step, slots: s, running: [...rec.running], waiting: [...rec.waiting], done: [...done], refusedWithRoom: false, count: count(s) })
    }
    return frames
  }
  type Run = { r: number; start: number; size: number; stored: number }
  const owner: number[] = new Array(slots).fill(-1)
  let running: Run[] = []
  const waiting: number[] = []
  const done: number[] = []
  const pending = reqs.map((_, i) => i)
  const firstFit = (size: number) => {
    for (let i = 0; i + size <= slots; i++) {
      let ok = true
      for (let j = i; j < i + size; j++) if (owner[j] !== -1) { ok = false; i = j; break }
      if (ok) return i
    }
    return -1
  }
  for (let step = 0; step < limit && (pending.length || waiting.length || running.length); step++) {
    while (pending.length && (reqs[pending[0]].at ?? 0) <= step) waiting.push(pending.shift()!)
    // 1. running requests feed one token each: its keys and values go into the booked chunk
    for (const x of running) x.stored += 1
    // 2. admit waiting requests in arrival order while a chunk fits (first fit); the prompt is stored at once
    let refusedWithRoom = false
    while (waiting.length) {
      const r = waiting[0], size = chunkSize(policy, reqs[r], maxLen)
      const start = firstFit(size)
      if (start < 0) { refusedWithRoom = owner.filter((o) => o === -1).length >= size; break }
      waiting.shift()
      for (let j = start; j < start + size; j++) owner[j] = r
      running.push({ r, start, size, stored: reqs[r].p })
    }
    const s: Slot[] = owner.map((o) => ({ r: o, kind: (o === -1 ? (refusedWithRoom ? 'external' : 'free') : 'free') as SlotKind, k: -1 }))
    for (const x of running) for (let k = 0; k < x.size; k++) s[x.start + k] = { r: x.r, kind: classify(x.r, k, x.stored), k }
    frames.push({ step, slots: s, running: running.map((x) => x.r), waiting: [...waiting], done: [...done], refusedWithRoom, count: count(s) })
    // 3. a request that has written its last token frees its whole chunk
    running = running.filter((x) => {
      if (x.stored - reqs[x.r].p + 1 < reqs[x.r].o) return true
      for (let j = x.start; j < x.start + x.size; j++) owner[j] = -1
      done.push(x.r)
      return false
    })
  }
  return frames
}

/** The share of each kind over a whole run, of the memory that is booked or lost (free memory left out, as in Figure 2). */
export function wasteShares(frames: WasteFrame[]) {
  const t: Record<SlotKind, number> = { token: 0, reserved: 0, internal: 0, external: 0, free: 0 }
  for (const f of frames) for (const k of Object.keys(t) as SlotKind[]) t[k] += f.count[k]
  const base = t.token + t.reserved + t.internal + t.external || 1
  return { token: (100 * t.token) / base, reserved: (100 * t.reserved) / base, internal: (100 * t.internal) / base, external: (100 * t.external) / base }
}
