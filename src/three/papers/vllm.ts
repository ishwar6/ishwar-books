import { Color, type Vector3 } from 'three'
import { at, film, mix, part, type Row } from './film'

// ---- Background: one address goes through the page table
const PAGE = 4096, TABLE = [5, 2, 7, 0]
export const walk = (v: number) => { const page = Math.floor(v / PAGE), offset = v % PAGE; return { page, offset, frame: TABLE[page], real: TABLE[page] * PAGE + offset } }
const num = (n: number) => n.toLocaleString('en-US')
export const createPages = film({
  view: { yaw: -0.35, pitch: 0.36 }, modes: ['10000', '4095', '4096'], length: 4, speed: 16,
  build(f) {
    const pages = f.boxes(4, 0.08), frames = f.boxes(8, 0.08), ball = f.balls(1), rods = f.rods(14), nP = [0, 1, 2, 3].map(() => f.name()), nF = Array.from({ length: 8 }, () => f.name()), tell = f.name(true)
    const P = (i: number) => at((i - 1.5) * 0.5, 0.6, -0.35), F = (i: number) => at((i - 3.5) * 0.4, -0.65, 0.4)
    return (mode, t, c) => {
      const a = walk(Number(mode)), hue = [c.amber, c.blue, c.green, c.violet]
      for (let i = 0; i < 4; i++) { const p = P(i), q = F(TABLE[i]); pages.set(i, p.x, p.y, p.z, 0.46, 0.2, 0.3, i === a.page ? hue[i] : f.dim(hue[i], 0.55)); rods.line(p, q, i === a.page ? 0.018 : 0.008, i === a.page ? hue[i] : f.dim(hue[i], 0.5)); nP[i](`page ${i}`, i === a.page ? c.text : c.muted, p.x, p.y, p.z, 0, -20) }
      for (let i = 0; i < 8; i++) { const q = F(i), from = TABLE.indexOf(i); frames.set(i, q.x, q.y, q.z, 0.36, 0.2, 0.3, from < 0 ? f.dim(c.muted, 0.6) : from === a.page ? hue[from] : f.dim(hue[from], 0.55)); nF[i](String(i), c.text, q.x, q.y, q.z + 0.15, 0, 20) }
      const k = part(t, 0.8, 2.6), off = (a.offset / PAGE - 0.5), from = P(a.page), to = F(a.frame)
      const x = mix(from.x + off * 0.38, to.x + off * 0.26, k), y = mix(from.y, to.y, k) + 0.15, z = mix(from.z, to.z, k)
      ball.set(0, x, y, z, 0.11, 0.11, 0.11, c.text)
      tell(t > 2.7 ? num(a.real) : num(Number(mode)), c.text, x, y, z, 0, t > 2.7 ? -24 : 26)
      return {
        rows: [['Page and offset', `page ${a.page}, offset ${num(a.offset)}`], ['The table says', `page ${a.page} is in frame ${a.frame}`], ['Real address', t > 2.7 ? num(a.real) : ' ', 'good']],
        say: mode === '10000' ? 'Look up the page, keep the offset.' : mode === '4095' ? 'The last byte of page 0.' : 'The next byte is far away in real memory.',
      }
    }
  },
})

// ---- Part 1: 100 cubes are all of the memory of the KV cache. Shares from Figure 2 of the paper.
const SHARE: Record<string, { name: string; parts: [string, number][]; say: string }> = {
  max: { name: 'Orca (Max)', parts: [['tokens', 20.4], ['inside', 57.3]], say: 'Most of the memory is booked and empty.' },
  pow: { name: 'Orca (Pow2)', parts: [['tokens', 26.8], ['gaps', 41.6]], say: 'Now the gaps between chunks are lost.' },
  oracle: { name: 'Orca (Oracle)', parts: [['tokens', 38.2], ['later', 25.2], ['gaps', 36.6]], say: 'Even with perfect guesses, most is lost.' },
  vllm: { name: 'vLLM', parts: [['tokens', 96.3]], say: 'Small blocks on demand: nearly full.' },
}
export const createWaste = film({
  view: { yaw: -0.6, pitch: 0.58 }, modes: ['max', 'pow', 'oracle', 'vllm'], length: 3, speed: 6,
  build(f) {
    const cubes = f.boxes(100, 0.08), name = f.name(true), D = 0.22
    return (mode, t, c) => {
      const s = SHARE[mode], kinds: string[] = [], hue: Record<string, Color> = { tokens: c.green, inside: c.amber, gaps: c.pink, later: c.violet, rest: f.dim(c.muted, 0.35) }
      let sum = 0
      for (const [kind, v] of s.parts) { sum += v; while (kinds.length < Math.round(sum)) kinds.push(kind) }
      while (kinds.length < 100) kinds.push('rest')
      for (let i = 0; i < 100; i++) {
        const k = kinds[i], real = k === 'tokens', on = t > 0.2 + i * 0.016, h = on ? (real ? 0.42 : 0.1) : 0.03
        cubes.set(i, (i % 10 - 4.5) * D, -0.4 + h / 2, (4.5 - Math.floor(i / 10)) * D, D * 0.88, h, D * 0.88, on ? hue[k] : f.dim(c.muted, 0.6))
      }
      name(`real tokens: ${s.parts[0][1]}%`, c.green, 0, 0.05, 1, 0, 52)
      const said: Record<string, string> = { inside: 'Empty inside a chunk', gaps: 'Gaps between chunks', later: 'Booked for later tokens' }
      const other = 100 - s.parts.reduce((a, [, v]) => a + v, 0), rows: Row[] = [['Real tokens (green)', `${s.parts[0][1]}%`, mode === 'vllm' ? 'good' : 'bad'], ...s.parts.slice(1).map(([k, v]) => [said[k], `${v}%`] as Row)]
      if (other > 0.05) rows.push([mode === 'vllm' ? 'All waste' : 'Other waste (grey)', `${other.toFixed(1)}%`])
      return { rows, say: s.say }
    }
  },
})

// ---- Part 2: two seats, four requests. [name, steps, arrives]
const JOBS: [string, number, number][] = [['A', 2, 0], ['B', 5, 0], ['C', 2, 1], ['D', 3, 2]]
export function plan(style: 'batch' | 'step') {
  const runs: { job: number; seat: number; from: number }[] = []
  if (style === 'step') {
    const free = [0, 0]
    JOBS.forEach(([, n, arrives], job) => { const seat = free[0] <= free[1] ? 0 : 1, from = Math.max(free[seat], arrives); runs.push({ job, seat, from }); free[seat] = from + n })
  } else for (let i = 0, from = 0; i < JOBS.length; i += 2) { runs.push({ job: i, seat: 0, from }, { job: i + 1, seat: 1, from }); from += Math.max(JOBS[i][1], JOBS[i + 1][1]) }
  return { runs, end: Math.max(...runs.map((r) => r.from + JOBS[r.job][1])) }
}
const PLANS = { batch: plan('batch'), step: plan('step') }
export const createSeats = film({
  view: { yaw: -0.3, pitch: 0.55 }, modes: ['batch', 'step'], length: 8.4, speed: 9,
  build(f) {
    const work = f.boxes(12, 0.1), pad = f.boxes(16, 0.1), wait = f.balls(4), rods = f.rods(14), names = JOBS.map(() => f.name(true)), seats = [f.name(), f.name()], clock = f.name(), W = 0.37
    return (mode, t, c) => {
      const { runs, end } = PLANS[mode as 'batch' | 'step'], now = Math.min(end, Math.floor(Math.max(0, t - 0.3))), hue = [c.blue, c.amber, c.green, c.violet], X = (s: number) => -1.4 + (s + 0.5) * W, Z = (k: number) => 0.3 - k * 0.55
      let padding = 0, waited = 0, n = 0
      for (let s = 0; s <= 8; s++) rods.line(at(X(s - 0.5), -0.25, 0.62), at(X(s - 0.5), -0.25, -0.55), 0.005, f.dim(c.muted, 0.4))
      runs.forEach(({ job, seat, from }) => {
        const [name, steps, arrives] = JOBS[job]
        for (let s = 0; s < steps; s++) { if (from + s < now) work.set(n, X(from + s), -0.12, Z(seat), W * 0.9, 0.22, 0.32, hue[job]); n++ }
        if (from < now || (from === now && now < end)) names[job](name, hue[job], X(from + Math.min(steps, Math.max(1, now - from)) / 2 - 0.5), 0, Z(seat), 0, -16)
        else if (arrives <= now) { wait.set(job, X(job - 1.6), -0.15, 1.05, 0.2, 0.2, 0.2, hue[job]); names[job](`${name} waits`, hue[job], X(job - 1.6) + (job === 2 ? 0 : 0.35), -0.15, 1.05, 0, 20) }
        waited += Math.max(0, Math.min(now, from) - arrives)
      })
      let p = 0
      for (let seat = 0; seat < 2; seat++) for (let s = 0; s < now; s++) {
        const used = runs.some((r) => r.seat === seat && s >= r.from && s < r.from + JOBS[r.job][1]), held = mode === 'batch'
        if (!used && held) { padding++; pad.set(p++, X(s), -0.19, Z(seat), W * 0.9, 0.08, 0.32, f.dim(c.pink, 0.15)) }
      }
      seats[0]('slot 1', c.text, X(8), -0.12, Z(0), -6, 0); seats[1]('slot 2', c.text, X(8), -0.12, Z(1), -6, 0)
      clock(now ? `step ${now}` : 'start', c.text, X(Math.max(0, now - 1)), -0.2, -0.62, 0, -14)
      return {
        rows: [['Step', `${now} of ${end}`, now === end ? (mode === 'step' ? 'good' : 'bad') : undefined], ['Padding (pink)', String(padding), padding ? 'bad' : 'good'], ['Steps waited by C and D', String(waited), mode === 'batch' ? 'bad' : 'good']],
        say: mode === 'batch' ? 'The short request holds its slot for nothing.' : 'A free slot is filled at the next step.',
      }
    }
  },
})

// ---- Part 3: two requests in one pool of nine blocks, the run of Figure 7
const A = ['Four', 'score', 'and', 'seven', 'years', 'ago', 'our', 'fathers', 'brought'], B = ['It', 'was', 'the', 'best', 'of', 'times'], HOME = { A: [7, 1, 3], B: [5, 2], C: [0, 4, 6] }
const HAVE: Record<string, { A: number; B: number; C: number }> = { i1: { A: 7, B: 4, C: 0 }, i2: { A: 8, B: 5, C: 0 }, i3: { A: 9, B: 6, C: 0 }, end: { A: 0, B: 6, C: 9 } }
export const createPool = film({
  view: { yaw: -0.3, pitch: 0.72 }, modes: ['i1', 'i2', 'i3', 'end'], length: 2.6, speed: 6,
  build(f) {
    const trays = f.boxes(9, 0.04), tokens = f.boxes(24, 0.15), names = Array.from({ length: 9 }, () => f.name()), fresh = [f.name(true), f.name(true)]
    const spot = (b: number) => ({ x: (b % 3 - 1) * 0.98, z: (Math.floor(b / 3) - 1) * 0.72 }), LOW = -0.35
    return (mode, t, c) => {
      const have = HAVE[mode], hue = { A: c.amber, B: c.blue, C: c.green }, used = new Map<number, 'A' | 'B' | 'C'>()
      let n = 0
      ;(['A', 'B', 'C'] as const).forEach((r) => {
        const size = r === 'B' ? 6 : 9
        for (let k = 0; k < size; k++, n++) {
          const b = HOME[r][Math.floor(k / 4)], s = spot(b), last = mode !== 'i1' && mode !== 'end' && k === have[r] - 1
          if (k >= have[r]) continue
          used.set(b, r)
          const down = mode === 'i1' || (mode === 'end' && r === 'C') ? t > 0.3 + k * 0.14 : !last || t > 0.9
          if (!down && !last) continue
          const x = s.x + (k % 4 - 1.5) * 0.2
          tokens.set(n, x, LOW + (down ? 0.14 : 0.75), s.z, 0.17, 0.2, 0.3, hue[r])
          if (last) fresh[r === 'A' ? 0 : 1]((r === 'A' ? A : B)[k], hue[r], x, LOW + (down ? 0.14 : 0.75), s.z, 0, -24)
        }
      })
      for (let b = 0; b < 9; b++) { const s = spot(b), r = used.get(b); trays.set(b, s.x, LOW, s.z, 0.88, 0.06, 0.46, r ? f.dim(hue[r], 0.55) : f.dim(c.muted, 0.6)); names[b](`${b}`, r ? hue[r] : c.muted, s.x - 0.44, LOW, s.z + 0.23, 6, 12) }
      const list = (r: 'A' | 'B' | 'C') => HOME[r].slice(0, Math.ceil(have[r] / 4)).join(', ')
      return {
        rows: [mode === 'end' ? ['C, 9 tokens, has blocks', list('C'), 'good'] : [`A, ${have.A} tokens, has blocks`, list('A'), mode === 'i3' ? 'good' : undefined], [`B, ${have.B} tokens, has blocks`, list('B'), mode === 'i2' ? 'good' : undefined], ['Free blocks', String(9 - used.size)]],
        say: { i1: 'Both prompts go into blocks of four.', i2: 'B is full, so it gets one more block.', i3: 'Now A needs a block, and B does not.', end: 'A is gone. Any free block fits C.' }[mode],
      }
    }
  },
})

// ---- Part 4: copy-on-write in three moments
export const createCow = film({
  view: { yaw: -0.3, pitch: 0.3 }, modes: ['share', 'a1', 'a2'], length: 3.6, speed: 7,
  build(f) {
    const tables = f.boxes(4, 0.1), trays = f.boxes(3, 0.04), tokens = f.boxes(13, 0.15), rods = f.rods(6), heads = [f.name(true), f.name(true)], counts = [0, 1, 2].map(() => f.name()), words = [f.name(), f.name()]
    const BX: Record<number, number> = { 7: -0.95, 1: 0.02, 3: 1.0 }, LOW = -0.65, tab = (who: number, row: number) => at((who ? 0.75 : -0.75) + (row ? 0.2 : -0.2), 0.7, -0.2)
    return (mode, t, c) => {
      const split = mode === 'a2' || (mode === 'a1' && t > 1), hue = [c.amber, c.blue], maps = [[7, split ? 3 : 1], [7, 1]], count: Record<number, number> = { 7: 2, 1: split ? 1 : 2, 3: split ? 1 : 0 }
      maps.forEach((m, who) => {
        m.forEach((b, row) => {
          const p = tab(who, row)
          tables.set(who * 2 + row, p.x, p.y, p.z, 0.36, 0.2, 0.3, hue[who])
          rods.line(p, at(BX[b] + (who ? 0.1 : -0.1), LOW + 0.3, 0.1), 0.014, hue[who])
        })
        heads[who](who ? 'answer A2' : 'answer A1', hue[who], (who ? 0.75 : -0.75), 0.8, -0.2, 0, -26)
      })
      const fill = (b: number, i: number, k: number, col: Color, up = 0) => tokens.set(i, BX[b] + (k - 1.5) * 0.19, LOW + 0.14 + up, 0.1, 0.16, 0.2, 0.34, col)
      ;[7, 1, 3].forEach((b, n) => {
        trays.set(n, BX[b], LOW, 0.1, 0.84, 0.05, 0.5, count[b] ? f.dim(c.text, 0.6) : f.dim(c.muted, 0.65))
        counts[n](count[b] ? `block ${b}, used by ${count[b]}` : `block ${b}, free`, count[b] > 1 ? c.green : c.text, BX[b], LOW, 0.35, 0, n === 1 ? 36 : 20)
      })
      for (let k = 0; k < 4; k++) fill(7, k, k, c.green)
      for (let k = 0; k < 3; k++) fill(1, 4 + k, k, split ? c.blue : c.green)
      if (split) for (let k = 0; k < 3; k++) fill(3, 7 + k, k, c.amber)
      if (split && (mode === 'a2' || t > 2)) { fill(3, 10, 3, c.pink); words[0]('fathers', c.pink, BX[3] + 0.28, LOW + 0.3, 0.1, 0, -14) }
      if (mode === 'a2' && t > 1) { fill(1, 11, 3, c.pink); words[1]('mothers', c.pink, BX[1] + 0.28, LOW + 0.3, 0.1, 0, -14) }
      return {
        rows: [['Block 7, full', 'shared by both', 'good'], ['Block 1', count[1] === 2 ? 'shared by both' : 'only A2 uses it'], ['Blocks copied', split ? '1' : '0', 'good'], ['Blocks without sharing', '4']],
        say: { share: 'One prompt, two tables, two blocks.', a1: 'A1 must write, so it copies one block first.', a2: 'A2 is alone in block 1 and writes at once.' }[mode],
      }
    }
  },
})

// ---- Part 5: one cashier who serves 10 people a minute
const MU = 10
export const stay = (rate: number) => 1 / (MU - rate)
export const createQueue = film({
  view: { yaw: -0.45, pitch: 0.5 }, modes: ['5', '8', '9', '9.9'], length: 3.2, speed: 6,
  build(f) {
    const people = f.balls(99), desk = f.boxes(1, 0.1), name = f.name(true), COLS = 11, D = 0.235
    return (mode, t, c) => {
      const rate = Number(mode), n = Math.round(rate * stay(rate)), w = stay(rate) * 60, come = Math.min(n, Math.floor(Math.max(0, t - 0.2) * Math.max(3, n / 2.2)))
      desk.set(0, -1.35, -0.1, -0.95, 0.3, 0.45, 0.35, c.amber)
      name('the cashier', c.amber, -1.35, 0.12, -0.95, 12, -22)
      for (let i = 0; i < come; i++) {
        const r = Math.floor(i / COLS), k = r % 2 ? COLS - 1 - (i % COLS) : i % COLS   // the line turns at the wall
        people.set(i, -1.05 + k * D, -0.22, -0.95 + r * D, 0.17, 0.22, 0.17, i ? f.dim(c.blue, 0.1 + (i % 3) * 0.12) : c.green)
      }
      return {
        rows: [['People who come', `${mode} a minute`], ['Spare speed', `${(MU - rate).toFixed(rate % 1 ? 1 : 0)} a minute`], ['Mean time in the shop', w < 60 ? `${Math.round(w)} seconds` : `${Math.round(w / 60)} minute${w > 61 ? 's' : ''}`, rate > 8 ? 'bad' : 'good'], ['People in the shop', String(n), rate > 8 ? 'bad' : undefined]],
        say: { 5: 'Half the speed: a short visit.', 8: 'More people, still a short line.', 9: 'One more person a minute: twice the time.', 9.9: 'The last 10% costs more than the first 90%.' }[mode],
      }
    }
  },
})

// ---- Part 6: one engine step as a ring of five stations
const STOPS: [string, string, string][] = [['schedule', 'A to slot 7, B to 15', 'find free places'], ['copy blocks', 'nothing to copy now', 'copy before you write'], ['run the model', 'a batch of 2 tokens', 'the big GPU job'], ['sample', '“the” for both', 'scores become a token'], ['tidy up', 'nobody is done', 'free the blocks']]
export const createEngine = film({
  view: { yaw: -0.25, pitch: 0.62 }, modes: ['once', 'on'], length: (m) => (m === 'once' ? 8.5 : 11), speed: 12,
  build(f) {
    const stops = f.boxes(5, 0.12), loads = f.boxes(2, 0.2), out = f.boxes(8, 0.15), rods = f.rods(64), names = STOPS.map(() => f.name()), tell = f.name(true), R = 1.05
    const P = (u: number, y = 0, r = R): Vector3 => { const a = -Math.PI / 2 + (u / 5) * Math.PI * 2; return at(Math.cos(a) * r * 1.15, y - 0.15, Math.sin(a) * r * 0.9) }
    return (mode, t, c) => {
      const once = mode === 'once', speed = once ? 1.7 : 0.55, s = Math.min(once ? 4 : 19.99, Math.max(0, t - 0.2) / speed), at5 = Math.floor(s) % 5, move = part(s % 1, 0.65, 1), u = once && s >= 4 ? 4 : Math.floor(s) + move, round = Math.floor(s / 5) + 1
      for (let i = 0; i < 60; i++) rods.line(P((i / 60) * 5), P(((i + 1) / 60) * 5), 0.008, f.dim(c.muted, 0.35))
      STOPS.forEach(([name], i) => { const p = P(i), on = i === at5; stops.set(i, p.x, p.y, p.z, 0.34, on ? 0.2 : 0.12, 0.34, on ? (i === 2 ? c.green : c.amber) : f.dim(c.muted, 0.35)); names[i](name, on ? c.text : c.muted, p.x, p.y, p.z, [0, 30, 20, -20, -26][i], [-30, -26, 30, 30, -26][i]) })
      const p = P(u, 0.24)
      loads.set(0, p.x - 0.09, p.y, p.z, 0.15, 0.15, 0.15, c.blue); loads.set(1, p.x + 0.09, p.y, p.z, 0.15, 0.15, 0.15, c.violet)
      const made = Math.floor((s + 1) / 5) + (once && s >= 3 ? 0 : 0)
      for (let i = 0; i < Math.min(4, once ? (s >= 3 ? 1 : 0) : made); i++) { out.set(i * 2, -0.1, -0.1, 0.25 - i * 0.17, 0.15, 0.12, 0.13, c.blue); out.set(i * 2 + 1, 0.1, -0.1, 0.25 - i * 0.17, 0.15, 0.12, 0.13, c.violet) }
      if ((once ? s >= 3 : made > 0)) tell('new tokens', c.text, 0, -0.1, 0.35, 0, 20)
      return {
        rows: once ? [['Now', STOPS[at5][0]], ['In this step', STOPS[at5][1]], ['Its job', STOPS[at5][2]]] : [['Engine steps', `${Math.min(4, round)} of 4`], ['Requests in the batch', '2, A and B'], ['New tokens for each', String(Math.min(4, made)), 'good']],
        say: once ? 'One step gives each request one token.' : 'The engine repeats this until no work is left.',
      }
    }
  },
})
