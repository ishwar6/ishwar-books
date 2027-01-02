import { type Vector3 } from 'three'
import { at, film, mix, part, type Row } from './film'

// ---- Background: BERT fills eight blanks, the surest one first. The order and p are the output of our run.
const WORDS = ['not', 'to', 'be', 'alone', 'for', 'a', 'while', '.'], SURE: [number, number][] = [[7, 0.98], [0, 0.54], [1, 0.41], [5, 0.15], [4, 0.3], [6, 0.5], [2, 0.53], [3, 0.49]]
export const createFill = film({
  view: { yaw: -0.3, pitch: 0.36 }, modes: ['sure', 'left'], length: 8.6, speed: 8,
  build(f) {
    const slots = f.boxes(8, 0.08), towers = f.boxes(8, 0.06), names = WORDS.map(() => f.name()), now = f.name(true), X = (i: number) => (i - 3.5) * 0.43, LOW = -0.6
    return (mode, t, c) => {
      const sure = mode === 'sure', n = Math.min(8, Math.floor(t)), order = sure ? SURE.map(([i]) => i) : WORDS.map((_, i) => i)
      WORDS.forEach((w, i) => {
        const turn = order.indexOf(i), filled = turn < n, fresh = turn === n - 1, h = sure ? SURE[turn][1] * 1.15 : 0.12
        slots.set(i, X(i), LOW, 0, 0.36, 0.08, 0.36, filled ? f.dim(c.green, 0.35) : f.dim(c.amber, 0.25))
        if (filled) towers.set(i, X(i), LOW + 0.05 + h / 2, 0, 0.22, h, 0.22, fresh ? c.green : f.dim(c.green, 0.3))
        names[i](filled ? w : '?', filled ? c.text : c.amber, X(i), LOW, 0.18, 0, 20 + (i % 2 ? 15 : 0))
        if (fresh) now(sure ? `step ${n}: p = ${SURE[turn][1].toFixed(2)}` : `step ${n}`, c.green, X(i), LOW + h + 0.05, 0, 0, -20)
      })
      return {
        rows: [['Blanks filled', `${n} of 8`], ['Order', sure ? 'the surest blank first' : 'from left to right'], ['Filled first', n ? (sure ? 'the full stop, 0.98' : 'the word after “is”') : ' '], ['Sees words on the right', sure ? 'yes' : 'no', sure ? 'good' : 'bad']],
        say: sure ? 'It writes from both ends to the middle.' : 'A left-to-right model has only one order.',
      }
    }
  },
})

// ---- Part 1: what the blank can see
const LINE = ['I', 'went', 'to', 'the', '', 'to', 'deposit', 'my', 'paycheck']
export const createSides = film({
  view: { yaw: -0.2, pitch: 0.4 }, modes: ['left', 'both'], length: 3.4, speed: 6,
  build(f) {
    const words = f.boxes(9, 0.12), tower = f.boxes(2, 0.06), rods = f.rods(9), names = LINE.map(() => f.name()), best = f.name(true), X = (i: number) => (i - 4) * 0.4, Z = (i: number) => 0.75 - 0.075 * (i - 4) ** 2, LOW = -0.75
    return (mode, t, c) => {
      const both = mode === 'both', p = both ? 0.901 : 0.033, h = p * 1.35
      LINE.forEach((w, i) => {
        const sees = i < 4 || (both && i > 4)
        if (i !== 4) { words.set(i, X(i), LOW, Z(i), 0.3, 0.14, 0.2, sees ? (i < 4 ? c.blue : c.violet) : f.dim(c.muted, 0.6)); rods.line(at(X(i), LOW + 0.08, Z(i)), at(X(4), LOW + 0.08, -0.35), 0.014, i < 4 ? c.blue : c.violet, sees ? part(t, 0.3, 1.5) : 0) }
        if (w) names[i](w, sees ? c.text : f.dim(c.muted, 0.3), X(i), LOW, Z(i), 0, i % 2 ? 36 : 20)
      })
      tower.set(1, X(4), LOW + 0.72, -0.35, 0.33, 1.36, 0.01, f.dim(c.muted, 0.75))
      if (t > 1.5) { tower.set(0, X(4), LOW + 0.05 + h / 2, -0.35, 0.3, Math.max(h, 0.03), 0.3, both ? c.green : c.amber); best(both ? 'bank: 0.901' : 'best guess: 0.033', both ? c.green : c.amber, X(4), LOW + 0.05 + h, -0.35, 0, -22) }
      return {
        rows: [['Model', both ? 'BERT' : 'GPT-2'], ['Words the blank sees', both ? '8, on both sides' : '4, on the left', both ? 'good' : undefined], ['Chance of its best word', t > 1.5 ? String(p) : ' ', both ? 'good' : 'bad']],
        say: both ? 'The clue was on the right.' : 'The blank can be any place you go to.',
      }
    }
  },
})

// ---- Part 2: three vectors added. The lengths are those of “dog”. The small tilt makes the sum as long as on the page.
const SIZE = [1.069, 0.897, 0.494], SUM = 1.522, NORMED = 16.659
const TILT = (SUM ** 2 - SIZE.reduce((a, s) => a + s * s, 0)) / (2 * SIZE[0] * SIZE[1])
export const createSum = film({
  view: { yaw: -0.5, pitch: 0.32 }, modes: ['add', 'norm'], length: 4.4, speed: 6,
  build(f) {
    const rods = f.rods(24), tips = f.balls(5), names = [f.name(), f.name(), f.name()], all = f.name(true)
    return (mode, t, c) => {
      const S = mode === 'add' ? 1 : mix(1, 0.115, part(t, 0.3, 1.6)), O = at(-0.7, -0.7, 0.4), hue = [c.blue, c.amber, c.violet]
      const steps = [at(SIZE[0], 0, 0), at(TILT * SIZE[1], Math.sqrt(1 - TILT ** 2) * SIZE[1], 0), at(0, 0, -SIZE[2])]
      const end: Vector3[] = [O.clone()]
      steps.forEach((s) => end.push(end[end.length - 1].clone().addScaledVector(s, S)))
      for (let i = 0; i < 3; i++) {
        const k = mode === 'add' ? part(t, 0.3 + i * 0.9, 1.1 + i * 0.9) : 1
        rods.line(end[i], end[i + 1], 0.025 * Math.max(S, 0.4), hue[i], k)
        if (k > 0.98 && S > 0.5) { tips.set(i, end[i + 1].x, end[i + 1].y, end[i + 1].z, 0.08, 0.08, 0.08, hue[i]); const p = end[i].clone().add(end[i + 1]).multiplyScalar(0.5); names[i](['token “dog”', 'segment A', 'position 2'][i], hue[i], p.x, p.y, p.z, i === 1 ? 42 : i === 2 ? -36 : 0, i === 0 ? 17 : i === 2 ? -17 : 0) }
      }
      const way = end[3].clone().sub(O).normalize(), sum = mode === 'add' ? part(t, 3.1, 3.9) * SUM : mix(SUM, NORMED, part(t, 1.9, 3.6)), tip = O.clone().addScaledVector(way, sum * S)
      if (sum > 0.01) { rods.line(O, tip, 0.036, c.green); tips.set(4, tip.x, tip.y, tip.z, 0.12, 0.12, 0.12, c.green); all(mode === 'add' ? 'the sum' : 'after LayerNorm', c.green, tip.x, tip.y, tip.z, 0, -22) }
      const rows: Row[] = mode === 'add'
        ? [['Token, length', '1.069'], ['Segment, length', '0.897'], ['Position, length', '0.494'], ['Their sum, length', t > 3.9 ? '1.522' : ' ', 'good']]
        : [['Before LayerNorm', '1.522'], ['After LayerNorm', t > 3.6 ? '16.659' : ' ', 'good'], ['Numbers in the vector', '768, as before']]
      return { rows, say: mode === 'add' ? 'What it is, where it belongs, its place.' : 'Every token leaves on a similar scale.' }
    }
  },
})

// ---- Part 3: how a word sees itself through two layers
export const createLeak = film({
  view: { yaw: -0.5, pitch: 0.3 }, modes: ['one', 'two', 'mask'], length: (m) => (m === 'one' ? 3 : 4.6), speed: 14,
  build(f) {
    const plates = f.boxes(3, 0.03), nodes = f.balls(9), ball = f.balls(1), rods = f.rods(20), rowsN = [f.name(), f.name(), f.name()], words = [f.name(), f.name(), f.name()], end = f.name(true), X = (i: number) => (i - 1) * 0.72
    return (mode, t, c) => {
      const top = mode === 'one' ? 1 : 2, Y = (r: number) => (r - top / 2) * 0.78 - 0.05, P = (r: number, i: number) => at(X(i), Y(r), 0), hidden = mode === 'mask'
      for (let r = 0; r <= top; r++) {
        plates.set(r, 0, Y(r) - 0.11, 0, 2.05, 0.025, 0.6, f.dim(c.muted, 0.66))
        rowsN[r](r ? `layer ${r}` : 'input', c.muted, 1.02, Y(r) - 0.1, 0.3, 14, 14)
        for (let i = 0; i < 3; i++) nodes.set(r * 3 + i, X(i), Y(r), 0, 0.17, 0.17, 0.17, r === 0 && i === 1 ? (hidden ? c.muted : c.amber) : r === top && i === 1 ? c.text : f.dim(c.blue, 0.35))
        if (r) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (i !== j || hidden) rods.line(P(r - 1, j), P(r, i), 0.005, f.dim(c.muted, 0.35))
      }
      ;['the', hidden ? '[MASK]' : 'cat', 'sat'].forEach((w, i) => words[i](w, i === 1 && !hidden ? c.amber : c.text, X(i), Y(0) - 0.11, 0.3, 0, 16))
      const way = mode === 'one' ? [] : [P(0, 1), P(1, 2), P(2, 1)], s = Math.min(2, Math.max(0, (t - 0.5) / 1.5))
      if (mode === 'two') {
        for (let p = 0; p < 2; p++) rods.line(way[p], way[p + 1], 0.024, c.amber, Math.min(1, Math.max(0, s - p)))
        const p = Math.min(1, Math.floor(s)), q = way[p].clone().lerp(way[p + 1], s - p)
        ball.set(0, q.x, q.y, q.z, 0.24, 0.24, 0.24, c.amber)
      }
      if (mode === 'one') for (const j of [0, 2]) rods.line(P(0, j), P(1, 1), 0.018, c.green, part(t, 0.4, 1.8))
      if (hidden) for (const j of [0, 2]) { rods.line(P(0, j), P(1, j), 0.018, c.green, part(t, 0.4, 1.8)); rods.line(P(1, j), P(2, 1), 0.018, c.green, part(t, 1.9, 3.2)) }
      const over = t > (mode === 'one' ? 1.9 : 3.4)
      if (over) end(mode === 'two' ? '“cat” is back' : 'an honest guess', mode === 'two' ? c.amber : c.green, X(1), Y(top), 0, 0, -26)
      const rows: Record<string, Row[]> = {
        one: [['May read its own word', 'no'], ['A way back to “cat”', 'none', 'good'], ['Loss on unseen text', '4.37']],
        two: [['May read its own word', 'no'], ['A way back to “cat”', s >= 2 ? 'through “sat”' : ' ', 'bad'], ['Loss on unseen text', s >= 2 ? '0.90, it copies' : ' ', 'bad']],
        mask: [['May read every place', 'yes'], ['“cat” in the input', 'not there', 'good'], ['Layers allowed', 'as many as you like', 'good']],
      }
      return { rows: rows[mode], say: { one: 'One layer is honest, but shallow.', two: 'The neighbour passes the answer on.', mask: 'Nothing to copy, in any layer.' }[mode] }
    }
  },
})

// ---- Part 4: the toy span table as towers
const START = [0.5, 1, 3, 0.2], STOP = [2.8, 0.1, 1, 1.5]
export const spanScore = (i: number, j: number) => START[i] + STOP[j]
export const createSpan = film({
  view: { yaw: 0.6, pitch: 0.55 }, modes: ['all', 'legal'], length: 3.4, speed: 6,
  build(f) {
    const towers = f.boxes(16, 0.05), best = f.name(true), rowsN = [0, 1, 2, 3].map(() => f.name()), cols = [0, 1, 2, 3].map(() => f.name()), X = (j: number) => (j - 1.5) * 0.44, LOW = -0.75
    return (mode, t, c) => {
      const legal = mode === 'legal', top = legal ? [2, 3] : [2, 0]
      for (let i = 0; i < 4; i++) {
        rowsN[i](`start ${i}`, c.blue, X(0) - 0.25, LOW, X(i), -26, 4)
        cols[i](`end ${i}`, c.violet, X(i), LOW, X(3) + 0.25, 0, 18)
        for (let j = 0; j < 4; j++) {
          const ok = j >= i, off = legal && !ok && t > 0.8, win = t > 1.8 && i === top[0] && j === top[1], h = off ? 0.03 : (spanScore(i, j) / 5.8) * 1.35
          towers.set(i * 4 + j, X(j), LOW + h / 2, X(i), 0.34, h, 0.34, win ? (legal ? c.green : c.pink) : off ? f.dim(c.muted, 0.5) : f.dim(c.blue, 0.25 + 0.1 * ((i + j) % 2)))
        }
      }
      if (t > 1.8) best(spanScore(top[0], top[1]).toFixed(1), legal ? c.green : c.pink, X(top[1]), LOW + (spanScore(top[0], top[1]) / 5.8) * 1.35, X(top[0]), 0, -20)
      return {
        rows: [['Spans compared', legal ? '10, end not before start' : 'all 16'], ['Highest tower', t > 1.8 ? (legal ? 'start 2, end 3' : 'start 2, end 0') : ' ', legal ? 'good' : 'bad'], ['Its score', t > 1.8 ? (legal ? '3.0 + 1.5 = 4.5' : '3.0 + 2.8 = 5.8') : ' ']],
        say: legal ? 'The best span that can be an answer.' : 'This one ends before it starts.',
      }
    }
  },
})

// ---- Part 5: which of the 13 hidden states go to the tagger
const PICK: Record<string, { from: number[]; f1: string; size: string; say: string }> = {
  emb: { from: [0], f1: '91.0', size: '768', say: 'No context yet: the weakest choice.' },
  last: { from: [12], f1: '94.9', size: '768', say: 'The top layer is not the best one.' },
  second: { from: [11], f1: '95.6', size: '768', say: 'One layer lower gives more.' },
  four: { from: [9, 10, 11, 12], f1: '96.1', size: '4 × 768 = 3,072', say: 'Only 0.3 behind the fine-tuned model.' },
}
export const createLayers = film({
  view: { yaw: -0.5, pitch: 0.24 }, modes: ['emb', 'last', 'second', 'four'], length: 2.4, speed: 6,
  build(f) {
    const slabs = f.boxes(13, 0.06), out = f.boxes(13, 0.06), low = f.name(), high = f.name(), got = f.name(true), Y = (l: number) => (l - 6) * 0.165
    return (mode, t, c) => {
      const p = PICK[mode]
      for (let l = 0; l < 13; l++) {
        const on = p.from.includes(l)
        slabs.set(l, -0.6, Y(l), 0, 1.0, 0.1, 0.8, on ? c.amber : l ? f.dim(c.blue, 0.35) : f.dim(c.muted, 0.2))
        if (on && t > 0.5) { const n = p.from.indexOf(l); out.set(l, 0.85, (n - (p.from.length - 1) / 2) * 0.24 + Y(mode === 'four' ? 8 : Math.max(1, Math.min(10, l))), 0.1, 0.9, 0.22, 0.22, c.amber) }
      }
      low('embeddings', c.text, -0.6, Y(0), 0.4, 0, 20)
      high('layer 12', c.text, -0.6, Y(12), 0, 0, -26)
      if (t > 1) got('to the tagger', c.amber, 0.85, Y(mode === 'four' ? 8 : Math.max(1, Math.min(10, p.from[0]))) - p.from.length * 0.12, 0.1, 0, 20)
      return { rows: [['Taken from', { emb: 'the input vectors', last: 'layer 12', second: 'layer 11', four: 'layers 9 to 12' }[mode]!], ['Numbers for each word', p.size], ['F1 on the Dev set', t > 1 ? p.f1 : ' ', mode === 'four' ? 'good' : undefined], ['Fine-tuned BERT-base', '96.4']], say: p.say }
    }
  },
})

// ---- Part 6: one run for each pair, or one run for each text
const TEXTS = 12, pairs = (n: number) => (n * (n - 1)) / 2
export const createPairs = film({
  view: { yaw: -0.3, pitch: 0.6 }, modes: ['pair', 'single'], length: (m) => (m === 'pair' ? 6 : 3.6), speed: 12,
  build(f) {
    const texts = f.boxes(TEXTS, 0.15), dots = f.balls(TEXTS), rods = f.rods(pairs(TEXTS)), mark = f.name(true), links: [number, number][] = []
    for (let d = 1; d < TEXTS; d++) for (let i = 0; i + d < TEXTS; i++) links.push([i, i + d])
    return (mode, t, c) => {
      const pair = mode === 'pair', P = (i: number, y: number, r = 1.12) => { const a = (i / TEXTS) * Math.PI * 2; return at(Math.cos(a) * r, y, Math.sin(a) * r) }, runs = pair ? Math.min(links.length, Math.floor(Math.max(0, t - 0.4) * 13)) : Math.min(TEXTS, Math.floor(Math.max(0, t - 0.4) * 5))
      for (let i = 0; i < TEXTS; i++) {
        const p = P(i, -0.35), on = !pair && i < runs
        texts.set(i, p.x, p.y, p.z, 0.24, 0.12, 0.24, on ? c.green : c.text)
        if (on) { const q = P(i, 0.45, 0.62); dots.set(i, q.x, q.y, q.z, 0.13, 0.13, 0.13, c.green); rods.line(at(p.x, p.y, p.z), q, 0.008, c.green) }
      }
      if (pair) links.slice(0, runs).forEach(([a, b], n) => rods.line(P(a, -0.3), P(b, -0.3), n === runs - 1 ? 0.02 : 0.006, n === runs - 1 ? c.amber : f.dim(c.amber, 0.25)))
      else if (runs === TEXTS) mark('compare by cosine', c.green, 0, 0.8, 0, 0, -30)
      return {
        rows: [['BERT runs for 12 texts', `${runs}`, pair ? 'bad' : 'good'], ['For 10,000 texts', pair ? pairs(10000).toLocaleString('en-US') : '10,000', pair ? 'bad' : 'good'], ['Each run reads', pair ? 'two texts together' : 'one text']],
        say: pair ? 'The lines grow with the square.' : 'One vector each, then cheap arithmetic.',
      }
    }
  },
})
