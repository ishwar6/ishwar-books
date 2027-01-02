import { BufferAttribute, BufferGeometry, Color, DoubleSide, Mesh, MeshStandardMaterial } from 'three'
import { at, film, mix, part, type Row } from './film'

// ---- Background: the tool loop on the question about five bills. Numbers are the output of our run.
const STACK: Record<string, { name: string; who: 'person' | 'model' | 'tool' | 'bad' }[]> = {
  strict: [{ name: 'question', who: 'person' }, { name: 'thought', who: 'model' }, { name: 'action', who: 'model' }, { name: 'made-up result: 360.4', who: 'bad' }],
  loose: [{ name: 'question', who: 'person' }, { name: 'thought', who: 'model' }, { name: 'action', who: 'model' }, { name: 'real result: 380.35', who: 'tool' }, { name: 'answer', who: 'model' }],
}
export const createToolLoop = film({
  view: { yaw: -0.4, pitch: 0.26 }, modes: ['strict', 'loose'], length: (m) => (m === 'strict' ? 5.6 : 6.8), speed: 7,
  build(f) {
    const pile = f.boxes(5, 0.12), model = f.balls(1), tool = f.boxes(1, 0.1), rods = f.rods(4), names = [0, 1, 2, 3, 4].map(() => f.name()), nM = f.name(true), nT = f.name(true), LOW = -0.85
    return (mode, t, c) => {
      const items = STACK[mode], n = Math.min(items.length, Math.floor(t / 1.1) + 1), hue = { person: c.muted, model: c.blue, tool: c.green, bad: c.pink }, done = t > items.length * 1.1
      model.set(0, 1.1, 0.5, -0.2, 0.44, 0.44, 0.44, c.blue); tool.set(0, 1.1, -0.6, 0.1, 0.36, 0.36, 0.36, mode === 'loose' ? c.green : f.dim(c.muted, 0.5))
      nM('model', c.blue, 1.1, 0.72, -0.2, 0, -16); nT('calculator', mode === 'loose' ? c.green : c.muted, 1.1, -0.78, 0.1, -4, 20)
      items.slice(0, n).forEach((it, i) => {
        const fresh = i === n - 1 && t % 1.1 < 0.35 && !done, src = it.who === 'tool' ? at(1.1, -0.6, 0.1) : it.who === 'person' ? at(-0.6, 1, 0) : at(1.1, 0.5, -0.2), y = LOW + 0.14 + i * 0.27
        pile.set(i, fresh ? mix(src.x, -0.6, 0.35) : -0.6, fresh ? mix(src.y, y, 0.35) : y, 0, 1.3, 0.22, 0.6, hue[it.who])
        if (!fresh) names[i](it.name, c.text, -0.6, y, 0.3)
      })
      if (mode === 'loose' && n >= 4) { rods.line(at(0.1, LOW + 0.68, 0), at(1.1, -0.45, 0.1), 0.014, c.green, part(t, 2.6, 3.2)); rods.line(at(1.1, -0.45, 0.1), at(0.1, LOW + 0.95, 0), 0.014, c.green, part(t, 3.3, 3.8)) }
      return {
        rows: [['The parser accepts', mode === 'strict' ? 'only calculator[…]' : 'also a bare sum'], ['Calls to the calculator', mode === 'strict' ? '0' : n >= 4 ? '1' : '0', mode === 'strict' ? 'bad' : n >= 4 ? 'good' : undefined], ['Final answer', done ? (mode === 'strict' ? '118.4, wrong' : '380.35, right') : ' ', mode === 'strict' ? 'bad' : 'good'], ['Right answer', '380.35']],
        say: mode === 'strict' ? 'The harness finds no action to run.' : 'The same model, and one looser rule.',
      }
    }
  },
})

// ---- Part 1: the fault at case 12 shows up at case 80
const CASES = 80
export const createTrace = film({
  view: { yaw: -0.3, pitch: 0.5 }, modes: ['score', 'trace'], length: (m) => (m === 'score' ? 3.4 : 5), speed: 9,
  build(f) {
    const cases = f.boxes(CASES, 0.1), rods = f.rods(40), a = f.name(true), b = f.name(true)
    const P = (i: number) => { const u = i / (CASES - 1), w = -0.6 + u * Math.PI * 3.3, r = 1.3 - u * 0.75; return at(Math.cos(w) * r, -0.6 + u * 0.75, Math.sin(w) * r) }
    return (mode, t, c) => {
      const trace = mode === 'trace', seen = trace ? CASES : Math.floor(Math.min(1, t / 2.6) * CASES)
      for (let i = 0; i < CASES; i++) {
        const p = P(i), cause = i === 11, fall = i === CASES - 1, hot = (fall && seen === CASES) || (cause && trace && t > 2.4)
        if (i < seen) cases.set(i, p.x, p.y, p.z, hot ? 0.19 : 0.11, hot ? 0.19 : 0.11, hot ? 0.19 : 0.11, hot ? (fall ? c.pink : c.amber) : trace ? c.blue : f.dim(c.muted, 0.3))
      }
      const p = P(CASES - 1), q = P(11)
      if (seen === CASES) b('case 80: wrong answer', c.pink, p.x, p.y, p.z, 0, -26)
      if (trace) {
        const k = part(t, 0.8, 2.4), way = (u: number) => at(mix(p.x, q.x, u), mix(p.y, q.y, u) + Math.sin(u * Math.PI) * 0.35, mix(p.z, q.z, u))
        for (let s = 0; s < 24; s++) if (s / 24 < k) rods.line(way(s / 24), way((s + 1) / 24), 0.017, c.amber)
        if (t > 2.4) a('case 12: wrong label stored', c.amber, q.x, q.y, q.z, 0, 28)
      }
      return {
        rows: [['Feedback for one harness', trace ? 'the full traces' : 'one score'], ['Size in our run', trace ? '11,729 tokens' : '10 tokens'], ['Shows that it got worse', 'yes'], ['Shows why', trace ? (t > 2.4 ? 'yes, 68 cases back' : ' ') : 'no', trace ? 'good' : 'bad']],
        say: trace ? 'The record holds both moments.' : 'Something broke. Where did it start?',
      }
    }
  },
})

// ---- Part 2: the search loop, with a shelf that only grows
const STAGES = ['read', 'write', 'test', 'store']
export const createSearch = film({
  view: { yaw: -0.35, pitch: 0.4 }, modes: STAGES, length: 3, speed: 5,
  build(f) {
    const shelf = f.boxes(8, 0.06), fresh = f.boxes(2, 0.1), robot = f.balls(1), gate = f.boxes(1, 0.08), rods = f.rods(8), nS = f.name(), nR = f.name(), nG = f.name(), tell = f.name(true)
    const S = (i: number) => at(-1.15 + (i % 2) * 0.16, -0.75 + Math.floor(i / 1) * 0.16, 0.25 - (i % 2) * 0.1), ROBOT = at(0.15, 0.6, -0.35), GATE = at(1.0, -0.35, 0.2)
    return (mode, t, c) => {
      const stored = mode === 'store' && t > 1.3, n = stored ? 8 : 6
      for (let i = 0; i < n; i++) {
        const p = S(i), open = mode === 'read' && [1, 3, 4].includes(i) && t > 0.4 + [1, 3, 4].indexOf(i) * 0.6
        shelf.set(i, p.x + (open ? 0.22 : 0), p.y, p.z, 0.72, 0.1, 0.5, i >= 6 ? c.amber : open ? c.green : f.dim(c.blue, 0.25))
        if (open) rods.line(at(p.x + 0.55, p.y, p.z), ROBOT, 0.011, c.green)
      }
      robot.set(0, ROBOT.x, ROBOT.y, ROBOT.z, 0.42, 0.42, 0.42, mode === 'read' || mode === 'write' ? c.violet : f.dim(c.violet, 0.5))
      gate.set(0, GATE.x, GATE.y, GATE.z, 0.6, 0.6, 0.5, mode === 'test' ? f.dim(c.text, 0.25) : f.dim(c.muted, 0.5))
      for (let k = 0; k < 2; k++) {
        const e = (k - 0.5) * 0.32
        if (mode === 'write' && t > 0.5 + k * 0.6) fresh.set(k, ROBOT.x + 0.6, ROBOT.y - 0.05 + e, ROBOT.z + 0.1, 0.34, 0.1, 0.26, c.amber)
        if (mode === 'test') fresh.set(k, GATE.x, GATE.y + 0.42 + (t > 0.9 ? 0 : 0.35) + k * 0.16, GATE.z, 0.34, 0.1, 0.26, t > 1.8 ? c.amber : f.dim(c.amber, 0.3))
        if (mode === 'store' && !stored) fresh.set(k, mix(GATE.x, -0.6, part(t, 0.1, 1.2)), mix(0.1, 0.35, part(t, 0.1, 1.2)) + e * 0.5, 0.2, 0.34, 0.1, 0.26, c.amber)
      }
      nS(`folder: ${n} harnesses`, c.blue, S(0).x, S(0).y, S(0).z + 0.25, 24, 24)
      nR('proposer', c.violet, ROBOT.x, ROBOT.y, ROBOT.z, 0, -40)
      nG('frozen model', c.text, GATE.x, GATE.y - 0.3, GATE.z + 0.25, -14, 20)
      if (mode === 'write' && t > 1.6) tell('2 new files', c.amber, ROBOT.x + 0.6, ROBOT.y - 0.3, ROBOT.z, 0, 20)
      if (mode === 'test' && t > 1.8) tell('scores and traces', c.amber, GATE.x, GATE.y + 0.7, GATE.z, -24, -24)
      if (stored) tell('nothing is thrown away', c.amber, S(7).x, S(7).y, S(7).z, 50, -28)
      const rows: Record<string, Row[]> = {
        read: [['Algorithm 1, line', '8'], ['The proposer reads', 'the files that it chooses'], ['Who picks the parents', 'the proposer', 'good']],
        write: [['Algorithm 1, line', '9'], ['New harnesses', '2 in each round'], ['What is changed', 'code, never the model', 'good']],
        test: [['Algorithm 1, lines', '11 and 12'], ['First', 'check that it loads'], ['Then', 'a run on the search set'], ['Test set', 'not used here', 'good']],
        store: [['Algorithm 1, line', '12'], ['Each folder holds', 'code, scores, traces'], ['The folder', 'only grows', 'good']],
      }
      return { rows: rows[mode], say: { read: 'It opens a few folders, not all.', write: 'The idea becomes a file.', test: 'A broken file stops before the costly run.', store: 'The next round can read these two too.' }[mode] }
    }
  },
})

// ---- Part 3: Draft Verification searches twice. A made-up map: near points are similar cases.
const spread = (n: number) => { const a = n * 2.399963, r = 0.16 + 0.17 * Math.sqrt(n); return { x: Math.cos(a) * r, z: Math.sin(a) * r * 0.85 } }
const MAP = Array.from({ length: 46 }, (_, n) => { const p = spread(n + 1), reflux = p.x + 0.35 * p.z > -0.1 + 0.1 * Math.sin(n * 5); return { ...p, reflux, far: Math.hypot(p.x, p.z) } })
const nearest = (keep: (m: (typeof MAP)[number]) => boolean) => MAP.map((m, i) => ({ m, i })).filter(({ m }) => keep(m)).sort((a, b) => a.m.far - b.m.far).slice(0, 5).map(({ i }) => i)
const FIRST = nearest(() => true), FOR = nearest((m) => m.reflux), AGAINST = nearest((m) => !m.reflux)
export const createDraft = film({
  view: { yaw: -0.3, pitch: 0.72 }, modes: ['draft', 'check'], length: 3.6, speed: 7,
  build(f) {
    const dots = f.balls(46), me = f.balls(1), rods = f.rods(12), floor = f.discs(1), q = f.name(true), yes = f.name(true), no = f.name(true), LOW = -0.35
    return (mode, t, c) => {
      const check = mode === 'check', first = !check && t > 0.8, pick = check ? (t > 0.6 ? [...FOR, ...(t > 1.6 ? AGAINST : [])] : []) : first ? FIRST : []
      floor.set(0, 0, LOW - 0.09, 0, 2.9, 0.02, 2.5, f.dim(c.muted, 0.78))
      MAP.forEach((m, i) => {
        const on = pick.includes(i), hue = m.reflux ? c.amber : c.blue, s = on ? 0.16 : 0.09, y = on && check ? LOW + 0.35 : LOW
        dots.set(i, m.x * 1.0, y, m.z, s, s, s, on ? hue : f.dim(hue, 0.5))
        if (on) rods.line(at(0, LOW + 0.55, 0), at(m.x, y, m.z), 0.009, hue)
      })
      me.set(0, 0, LOW + 0.55, 0, 0.2, 0.2, 0.2, c.pink)
      q('the patient', c.pink, 0, LOW + 0.6, 0, 0, -28)
      if (check && t > 0.9) yes('cases with reflux', c.amber, 0.85, LOW + 0.3, 0.55, 0, 30)
      if (check && t > 1.9) no('other diseases', c.blue, -0.85, LOW + 0.3, 0.55, 0, 30)
      const own = FIRST.filter((i) => MAP[i].reflux).length
      return {
        rows: check
          ? [['Second search uses', 'the text and the draft', 'good'], ['Cases for the draft', '5'], ['Cases against it', t > 1.6 ? '5' : ' '], ['Examples in the prompt', t > 1.6 ? '10' : ' ']]
          : [['First search uses', 'the text only'], ['Examples in the prompt', first ? '5' : ' '], ['The draft', t > 2 ? 'acid reflux' : ' ']],
        say: check ? 'It looks for proof of a mistake.' : own > 2 ? 'Most of the five have reflux.' : 'A quick guess.',
      }
    }
  },
})

// ---- Part 4: BM25 as a hill. Across: how often the word occurs. Deep: how long the document is.
const K1 = 1.5, LEN = 0.75, AVG = 7.6, IDF = { prime: Math.log(3.5 / 2.5), remainder: Math.log(4.5 / 1.5) }
export const term = (hits: number, long: number) => (hits * (K1 + 1)) / (hits + K1 * (1 - LEN + (LEN * long) / AVG))
const DOCS: Record<string, { hits: number; long: number; word: 'prime' | 'remainder' }> = { d1: { hits: 1, long: 9, word: 'remainder' }, d2: { hits: 3, long: 11, word: 'prime' }, d4: { hits: 1, long: 4, word: 'prime' } }
export const createHill = film({
  view: { yaw: -0.42, pitch: 0.6 }, modes: ['d1', 'd2', 'd4'], length: 3, speed: 5,
  build(f) {
    const N = 24, MOST = 6, X = (h: number) => -1.2 + (h / MOST) * 2.4, Z = (l: number) => 0.9 - ((l - 3) / 10) * 1.8, Y = (v: number) => -0.7 + v * 0.56, pos = new Float32Array((N + 1) ** 2 * 3), index: number[] = []
    for (let i = 0; i <= N; i++) for (let j = 0; j <= N; j++) {
      const h = (i / N) * MOST, l = 3 + (j / N) * 10, o = i * (N + 1) + j
      pos.set([X(h), Y(term(h, l)), Z(l)], o * 3)
      if (i < N && j < N) index.push(o, o + 1, o + N + 1, o + 1, o + N + 2, o + N + 1)
    }
    const g = new BufferGeometry().setAttribute('position', new BufferAttribute(pos, 3))
    g.setIndex(index); g.computeVertexNormals()
    const hill = new Mesh(g, new MeshStandardMaterial({ side: DoubleSide, roughness: 0.7, transparent: true, opacity: 0.82 }))
    f.stage.root.add(hill)
    f.keep([X(0), X(MOST)].flatMap((x) => [Z(3), Z(13)].flatMap((z) => [at(x, Y(0), z), at(x, Y(term(MOST, 3)), z)])))
    const rods = f.rods(120), dots = f.balls(3), name = f.name(true), ax = f.name(), az = f.name()
    return (mode, t, c) => {
      hill.material.color.copy(f.dim(c.blue, 0.3))
      for (let h = 0; h <= MOST; h++) for (let s = 0; s < 6; s++) { const a = 3 + (s / 6) * 10, b = 3 + ((s + 1) / 6) * 10; rods.line(at(X(h), Y(term(h, a)) + 0.005, Z(a)), at(X(h), Y(term(h, b)) + 0.005, Z(b)), 0.005, c.blue) }
      for (const l of [3, 8, 13]) for (let s = 0; s < 18; s++) { const a = (s / 18) * MOST, b = ((s + 1) / 18) * MOST; rods.line(at(X(a), Y(term(a, l)) + 0.005, Z(l)), at(X(b), Y(term(b, l)) + 0.005, Z(l)), 0.005, c.blue) }
      for (const [id, d] of Object.entries(DOCS)) {
        const on = id === mode, v = term(d.hits, d.long), y = Y(v), k = on ? part(t, 0.3, 1.5) : 1
        dots.set(Number(id[1]) === 4 ? 2 : Number(id[1]) - 1, X(d.hits), mix(Y(0), y, k) + 0.07, Z(d.long), on ? 0.16 : 0.1, on ? 0.16 : 0.1, on ? 0.16 : 0.1, on ? c.amber : f.dim(c.text, 0.3))
        if (on) { rods.line(at(X(d.hits), Y(0), Z(d.long)), at(X(d.hits), y, Z(d.long)), 0.014, c.amber, k); if (t > 1.5) name(`document ${id[1]}: ${v.toFixed(4)}`, c.amber, X(d.hits), y, Z(d.long), 0, -34) }
      }
      rods.line(at(X(0), Y(0), Z(3)), at(X(MOST), Y(0), Z(3)), 0.008, c.muted); rods.line(at(X(MOST), Y(0), Z(3)), at(X(MOST), Y(0), Z(13)), 0.008, c.muted)
      ax('more hits →', c.text, 0.2, Y(0), 0.95, 0, 20); az('longer →', c.text, 1.25, Y(0), -0.1, 20, 14)
      const d = DOCS[mode], v = term(d.hits, d.long), idf = IDF[d.word]
      return {
        rows: [['It says', `“${d.word}” × ${d.hits}, ${d.long} tokens`], ['Height on the hill', t > 1.5 ? v.toFixed(4) : ' '], ['Rarity of the word', idf.toFixed(4)], ['Score', t > 1.5 ? (idf * v).toFixed(4) : ' ', mode === 'd1' ? 'good' : undefined]],
        say: { d1: 'Low on the hill, but the rare word wins.', d2: 'Three hits, and the hill is already flat.', d4: 'One hit counts more in a short text.' }[mode],
      }
    }
  },
})

// ---- Part 5: the best of many equal candidates. Each tower stands at the place that a sorted draw has on average.
const TRUE_ACC = 40, SD = Math.sqrt(0.4 * 0.6 * 100), LUCK: Record<string, string> = { 1: '0.0', 4: '5.1', 10: '7.6', 40: '10.7' }
/** The normal quantile, good to three digits. */
const quantile = (p: number) => { let lo = -6, hi = 6; const cdf = (x: number) => { const k = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989423 * Math.exp((-x * x) / 2), v = d * k * (0.3193815 + k * (-0.3565638 + k * (1.781478 + k * (-1.821256 + k * 1.330274)))); return x > 0 ? 1 - v : v }; for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (cdf(m) < p) lo = m; else hi = m } return (lo + hi) / 2 }
export const typical = (n: number) => Array.from({ length: n }, (_, i) => TRUE_ACC + SD * quantile((i + 1 - 0.375) / (n + 0.25)))
export const createLuck = film({
  view: { yaw: -0.5, pitch: 0.32 }, modes: ['1', '4', '10', '40'], length: 3.4, speed: 6,
  build(f) {
    const towers = f.boxes(40, 0.06), sheet = f.boxes(1, 0.01), best = f.name(true), line = f.name(), LOW = -0.75, S = 1.35 / 40
    return (mode, t, c) => {
      const n = Number(mode), scores = typical(n), cols = Math.min(8, n), rows = Math.ceil(n / cols), D = 0.32
      // the same shuffle every time: the sizes stand in no order
      const order = scores.map((_, i) => i).sort((a, b) => ((a * 17 + 5) % 41) - ((b * 17 + 5) % 41))
      order.forEach((rank, i) => {
        const x = (i % cols - (cols - 1) / 2) * D, z = (Math.floor(i / cols) - (rows - 1) / 2) * D, v = t > 0.3 ? scores[rank] : 1, win = rank === n - 1 && t > 1.5 && n > 1
        towers.set(i, x, LOW + (v * S) / 2, z, 0.2, v * S, 0.2, win ? c.pink : f.dim(c.blue, 0.25))
        if (rank === n - 1 && t > 1.5) best(n > 1 ? `best: ${scores[rank].toFixed(0)}%` : '40%', win ? c.pink : c.blue, x, LOW + v * S, z, 0, -22)
      })
      sheet.set(0, 0, LOW + TRUE_ACC * S, 0, 2.7, 0.008, Math.max(0.5, rows * D + 0.1), c.amber)
      line('true level: 40%', c.amber, -1.3, LOW + TRUE_ACC * S, rows * 0.16, 16, 16)
      return {
        rows: [['Candidates', mode], ['True accuracy of each', '40%'], ['Questions in the search set', '100'], ['Best looks too high by', `${LUCK[mode]} points`, n > 1 ? 'bad' : 'good']],
        say: { 1: 'One candidate has nobody to beat.', 4: 'Four tries already buy some luck.', 10: 'More tries, more luck.', 40: 'The winner is not better. It was lucky.' }[mode],
      }
    }
  },
})

// ---- Part 6: the 13 candidates of our run, on the search set and on the test set
const SEARCH = [32, 42, 26, 54, 34, 54, 56, 56, 50, 50, 56, 54, 58], TEST = [38, 42, 29, 53, 36, 53, 55, 55, 52, 52, 53, 50, 50]
export const createExam = film({
  view: { yaw: -0.3, pitch: 0.34 }, modes: ['search', 'test'], length: 3, speed: 4,
  build(f) {
    const towers = f.boxes(13, 0.06), rods = f.rods(1), a = f.name(true), b = f.name(true), LOW = -0.75, S = 1.35 / 58, col = new Color()
    return (mode, t, c) => {
      const test = mode === 'test', v = test && t > 0.4 ? TEST : SEARCH, order = v.map((_, i) => i).sort((x, y) => v[x] - v[y] || (x === 12 ? 1 : y === 12 ? -1 : y - x))
      if (test && t > 0.4) order.sort((x, y) => TEST[x] - TEST[y] || (x === 6 ? 1 : y === 6 ? -1 : y - x))
      order.forEach((i, rank) => {
        const x = (rank - 6) * 0.235, h = v[i] * S, hue = i === 12 ? c.pink : i === 6 ? c.green : col.copy(f.dim(c.blue, 0.45)).clone()
        towers.set(i, x, LOW + h / 2, 0, 0.18, h, 0.3, hue)
        if (i === 12 && t > 1.2) a(`012: ${v[i]}%`, c.pink, x, LOW + h, 0, test ? -10 : -6, test ? -44 : -22)
        if (i === 6 && t > 1.2) b(`006: ${v[i]}%`, c.green, x, LOW + h, 0, test ? -14 : -30, test ? -22 : -50)
      })
      rods.line(at(-1.6, LOW, 0.16), at(1.6, LOW, 0.16), 0.008, c.muted)
      return {
        rows: [['Messages', test ? '100, never shown before' : '50, used in the search'], ['Candidate 012', `${test ? 50 : 58}%`, test ? 'bad' : undefined], ['Candidate 006', `${test ? 55 : 56}%`, 'good'], ['Best candidate', test ? '006, tied with 007' : '012']],
        say: test ? 'The winner of the search falls by 8 points.' : 'Sorted by the score that the search sees.',
      }
    }
  },
})
